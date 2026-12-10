"""Tests for Layer 2 offline EEG preprocessing, QC, sharding, and bucket sampling."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from neobert.eeg.data import CHANNEL_3D_POSITIONS, EEGCollator, coords_from_names
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.preprocess import (
    PreprocessConfig,
    apply_reference,
    channel_bucket_id,
    pack_valid_mask,
    preprocess_and_qc,
    resample_poly_signal,
    sos_bandpass_notch,
    unpack_valid_mask,
)
from neobert.eeg.shards import (
    DistributedChannelBucketSampler,
    ShardedEEGDataset,
    ShardWriter,
    build_sharded_dataloader,
    verify_shard_corpus,
)

ALL_NAMES = list(CHANNEL_3D_POSITIONS.keys())
CH19 = ALL_NAMES[:19]
CH32 = ALL_NAMES[:32]
CH64 = ALL_NAMES[:64]


def _make_clean_eeg(
    n_channels: int,
    duration_sec: float = 15.0,
    sfreq: float = 256.0,
    seed: int = 0,
    amplitude_uv: float = 25.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sfreq))
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    # Mix of 10 Hz alpha + 20 Hz beta with channel-specific phase + pink-ish noise.
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    alpha = amplitude_uv * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases)
    beta = 0.4 * amplitude_uv * np.sin(2.0 * np.pi * 20.0 * t[None, :] + 2.0 * phases)
    noise = rng.normal(0.0, 5.0, size=(n_channels, n_samples))
    return (alpha + beta + noise).astype(np.float32)


def test_channel_bucket_mapping():
    assert channel_bucket_id(1) == 0
    assert channel_bucket_id(19) == 0
    assert channel_bucket_id(24) == 0
    assert channel_bucket_id(25) == 1
    assert channel_bucket_id(36) == 1
    assert channel_bucket_id(37) == 2
    assert channel_bucket_id(64) == 2
    assert channel_bucket_id(65) == 3
    assert channel_bucket_id(128) == 3
    with pytest.raises(ValueError):
        channel_bucket_id(0)


def test_valid_mask_bitmask_roundtrip():
    rng = np.random.default_rng(7)
    for n_ch in (1, 8, 19, 32, 64, 128):
        mask = rng.random(n_ch) > 0.3
        packed = pack_valid_mask(mask)
        restored = unpack_valid_mask(packed, n_ch)
        assert restored.dtype == bool
        assert np.array_equal(restored, mask)


def test_sos_bandpass_notch_and_polyphase_antialiasing():
    # Generate 10s signal at 512 Hz with:
    # - 10 Hz passband tone (preserved)
    # - 60 Hz line noise (notched)
    # - 180 Hz super-Nyquist tone (>128 Hz, must be suppressed by resample_poly)
    sfreq = 512.0
    t = np.arange(int(10 * sfreq), dtype=np.float64) / sfreq
    sig = (
        30.0 * np.sin(2.0 * np.pi * 10.0 * t)
        + 40.0 * np.sin(2.0 * np.pi * 60.0 * t)
        + 50.0 * np.sin(2.0 * np.pi * 180.0 * t)
    )[None, :]

    res = resample_poly_signal(sig, sfreq=512.0, target_sfreq=256.0)
    assert res.shape == (1, 2560)
    filt = sos_bandpass_notch(res, sfreq=256.0, bandpass=(0.5, 45.0), notch_freqs=(50.0, 60.0))

    freqs = np.fft.rfftfreq(filt.shape[-1], d=1.0 / 256.0)
    mag = np.abs(np.fft.rfft(filt[0]))
    p_10 = mag[np.argmin(np.abs(freqs - 10.0))]
    p_60 = mag[np.argmin(np.abs(freqs - 60.0))]
    # 180 Hz aliased into 256 Hz would land at |256 - 180| = 76 Hz (and also checked pre-filter).
    res_mag = np.abs(np.fft.rfft(res[0]))
    p_alias = res_mag[np.argmin(np.abs(freqs - 76.0))]
    p_10_res = res_mag[np.argmin(np.abs(freqs - 10.0))]

    assert p_10 > 20.0 * p_60
    assert p_10_res > 20.0 * p_alias


def test_apply_reference_protects_bipolar():
    x = np.arange(4 * 100, dtype=np.float32).reshape(4, 100) + 10.0
    avg = apply_reference(x, reference_type="average")
    assert np.allclose(avg.mean(axis=0), 0.0, atol=1e-4)

    bip = apply_reference(x, reference_type="bipolar")
    assert np.allclose(bip, x)

    # Bad channel excluded from CAR mean.
    x_bad = x.copy()
    x_bad[0] = 1e4
    valid = np.array([False, True, True, True])
    avg_clean = apply_reference(x_bad, reference_type="average", channel_valid=valid)
    assert np.allclose(avg_clean[1:].mean(axis=0), 0.0, atol=1e-4)


def test_preprocess_and_qc_flags_flatline_nan_and_artifacts():
    sig = _make_clean_eeg(19, duration_sec=15.0, sfreq=256.0, seed=1)
    # Channel 0: completely flatline across all 3 windows.
    sig[0, :] = 0.0
    # Channel 1: NaN in window 1 only.
    sig[1, 1280 + 100 : 1280 + 110] = np.nan
    # Window 2: massive artifact across 15 of 19 channels -> whole window fails QC.
    sig[:15, 2560 + 200] = 5000.0

    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0, max_abs_uv=500.0)
    qc = preprocess_and_qc(sig, sfreq=256.0, reference_type="average", config=cfg)

    assert qc.window_starts.shape == (3,)
    assert qc.window_pass.tolist() == [True, True, False]
    assert not qc.channel_window_valid[0, 0]
    assert not qc.channel_window_valid[1, 0]
    assert qc.channel_window_valid[0, 1]
    assert not qc.channel_window_valid[1, 1]
    assert np.isfinite(qc.signal_uv).all()
    assert np.abs(qc.signal_uv).max() <= cfg.max_abs_uv + 1e-4
    assert (qc.channel_iqr >= 1e-3).all()


@pytest.mark.parametrize("manifest_format", ["parquet", "jsonl"])
def test_shard_writer_verify_and_dataset_roundtrip(tmp_path, manifest_format):
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    # Small max_shard_bytes forces shard rotation inside B0.
    with ShardWriter(
        tmp_path,
        config=cfg,
        max_shard_bytes=120_000,
        manifest_format=manifest_format,
    ) as writer:
        sig_b0_a = _make_clean_eeg(19, duration_sec=20.0, sfreq=256.0, seed=10)
        sig_b0_a[2, :] = 0.0  # Dead channel 2 -> valid=False in dataset output.
        n1 = writer.add_record(
            sig_b0_a, CH19, sfreq=256.0, dataset_id="tuh_tueg", subject_id="p001", split="train"
        )
        sig_b1 = _make_clean_eeg(32, duration_sec=15.0, sfreq=500.0, seed=11)
        n2 = writer.add_record(
            sig_b1, CH32, sfreq=500.0, dataset_id="tdbrain", subject_id="s001", split="train"
        )
        sig_val = _make_clean_eeg(19, duration_sec=10.0, sfreq=256.0, seed=12)
        n3 = writer.add_record(
            sig_val, CH19, sfreq=256.0, dataset_id="tuh_tueg", subject_id="p002", split="val"
        )
        assert n1 == 4
        assert n2 == 3
        assert n3 == 2

    meta = verify_shard_corpus(tmp_path)
    assert meta["counts"]["windows"] == 9
    assert meta["counts"]["by_split"] == {"train": 7, "val": 2}
    # B0 should have rotated into >=2 shards due to max_shard_bytes=120_000.
    b0_shards = sorted((tmp_path / "shards").glob("B0_*.bin"))
    assert len(b0_shards) >= 2

    train_ds = ShardedEEGDataset(tmp_path, split="train", verify=True)
    val_ds = ShardedEEGDataset(tmp_path, split="val", verify=True)
    assert len(train_ds) == 7
    assert len(val_ds) == 2

    sample0 = train_ds[0]
    assert sample0["patches"].shape == (40, 19, 32)
    assert sample0["coords"].shape == (40, 19, 4)
    assert sample0["valid"].shape == (40, 19)
    assert not sample0["valid"][:, 2].any()
    assert torch.all(sample0["patches"][:, 2, :] == 0.0)
    # Fixed template coordinates must match coords_from_names(..., normalize=False).
    expected_xyz = coords_from_names(CH19, normalize=False)[:, :3]
    assert torch.allclose(sample0["coords"][0, :, :3], expected_xyz, atol=1e-5)

    # Pickle / worker fork safety.
    restored_ds = pickle.loads(pickle.dumps(train_ds))
    assert torch.allclose(restored_ds[0]["patches"], sample0["patches"])

    # End-to-end forward pass with EEGCollator -> EEGNeoBERT & LUNAEGNeoBERT.
    batch = EEGCollator()([train_ds[0], train_ds[4]])  # Mixed 19ch + 32ch
    model_cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=32,
        layer_types=("s", "t"),
        num_queries=8,
    )
    for model in (EEGNeoBERT(model_cfg), LUNAEGNeoBERT(model_cfg)):
        states = model(batch["patches"], batch["coords"], valid=batch["valid"])
        assert len(states) == model_cfg.num_hidden_layers + 1
        assert states[-1].shape == (2, 40 * 32, 32)
        assert torch.isfinite(states[-1]).all()

    # Tampering with manifest must fail SHA-256 verification.
    manifest_file = tmp_path / meta["manifest_file"]
    manifest_file.write_bytes(manifest_file.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_shard_corpus(tmp_path)


def test_shard_writer_anti_leakage_guards(tmp_path):
    sig = _make_clean_eeg(19, duration_sec=10.0, sfreq=256.0, seed=2)
    with ShardWriter(
        tmp_path / "strict",
        heldout_subject_ids={"tuh_tueg:tuab_patient_42"},
    ) as writer:
        with pytest.raises(ValueError, match="Held-out"):
            writer.add_record(
                sig, CH19, sfreq=256.0, dataset_id="BNCI2014_001", subject_id="s1", split="train"
            )
        with pytest.raises(ValueError, match="Held-out"):
            writer.add_record(
                sig,
                CH19,
                sfreq=256.0,
                dataset_id="tuh_tueg",
                subject_id="tuab_patient_42",
                split="train",
            )
        writer.add_record(
            sig, CH19, sfreq=256.0, dataset_id="tuh_tueg", subject_id="ok_01", split="train"
        )
        with pytest.raises(ValueError, match="Subject leakage"):
            writer.add_record(
                sig, CH19, sfreq=256.0, dataset_id="tuh_tueg", subject_id="ok_01", split="val"
            )

    # skip_heldout=True silently skips held-out corpora without failing.
    with ShardWriter(tmp_path / "skip", skip_heldout=True) as writer:
        written = writer.add_record(
            sig, CH19, sfreq=256.0, dataset_id="FACED", subject_id="s1", split="train"
        )
        assert written == 0


def test_distributed_channel_bucket_sampler_sync_cap_and_resume(tmp_path):
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(tmp_path, config=cfg) as writer:
        # B0: one mega-subject with 12 windows + smaller dataset with 4 windows.
        writer.add_record(
            _make_clean_eeg(19, duration_sec=60.0, sfreq=256.0, seed=20),
            CH19,
            sfreq=256.0,
            dataset_id="icare",
            subject_id="mega_icu",
            split="train",
        )
        writer.add_record(
            _make_clean_eeg(19, duration_sec=20.0, sfreq=256.0, seed=21),
            CH19,
            sfreq=256.0,
            dataset_id="harmnqeeg",
            subject_id="norm_1",
            split="train",
        )
        # B2: 64-channel corpus with 8 windows.
        writer.add_record(
            _make_clean_eeg(64, duration_sec=40.0, sfreq=256.0, seed=22),
            CH64,
            sfreq=256.0,
            dataset_id="lemon",
            subject_id="l_01",
            split="train",
        )

    ds = ShardedEEGDataset(tmp_path, split="train", verify=True)
    world_size = 2
    bucket_bs = {0: 2, 1: 2, 2: 2, 3: 1}
    samplers = [
        DistributedChannelBucketSampler(
            ds,
            bucket_batch_sizes=bucket_bs,
            world_size=world_size,
            rank=r,
            seed=42,
            max_windows_per_subject=4,
            dataset_alpha=0.5,
        )
        for r in range(world_size)
    ]

    batches_r0 = list(samplers[0])
    batches_r1 = list(samplers[1])
    assert len(batches_r0) == len(batches_r1) > 0

    # Every global step must have identical channel bucket across ranks and disjoint indices.
    mega_count = 0
    for b0, b1 in zip(batches_r0, batches_r1):
        buckets_0 = {ds.rows[i]["channel_bucket"] for i in b0}
        buckets_1 = {ds.rows[i]["channel_bucket"] for i in b1}
        assert len(buckets_0) == 1
        assert buckets_0 == buckets_1
        assert set(b0).isdisjoint(set(b1))
        for i in b0 + b1:
            if ds.rows[i]["canonical_subject_id"] == "icare:mega_icu":
                mega_count += 1

    # Per-subject cap=4 limits mega_icu to at most 4 windows before any oversampling.
    assert mega_count <= 4

    # Deterministic mid-epoch resume via set_step_offset.
    samplers[0].set_step_offset(1)
    resumed = list(samplers[0])
    assert resumed == batches_r0[1:]

    # build_sharded_dataloader smoke test.
    loader = build_sharded_dataloader(
        tmp_path, split="train", bucket_batch_sizes=bucket_bs, world_size=1, rank=0
    )
    first_batch = next(iter(loader))
    assert first_batch["patches"].dim() == 4
    assert first_batch["patches"].shape[1] == 40
    assert first_batch["patches"].shape[3] == 32


def test_recording_device_is_stored_and_defaults_to_eeg(tmp_path):
    from neobert.eeg.shards import ShardedEEGDataset

    corpus = tmp_path / "corpus"
    config = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(corpus, config=config) as writer:
        writer.add_record(
            _make_clean_eeg(19, duration_sec=15.0),
            CH19,
            sfreq=256.0,
            dataset_id="icare",
            subject_id="p1",
            split="train",
            device="ieeg",
        )
        writer.add_record(
            _make_clean_eeg(19, duration_sec=15.0, seed=2),
            CH19,
            sfreq=256.0,
            dataset_id="tuh_tueg",
            subject_id="p2",
            split="train",
        )

    dataset = ShardedEEGDataset(corpus, verify=False)
    devices = {rec["device"] for rec in dataset._recordings.values()}
    assert devices == {"ieeg", "eeg"}


def test_add_record_rejects_unknown_device(tmp_path):
    config = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(tmp_path / "corpus", config=config) as writer:
        with pytest.raises(ValueError, match="device must be one of"):
            writer.add_record(
                _make_clean_eeg(19, duration_sec=15.0),
                CH19,
                sfreq=256.0,
                dataset_id="icare",
                subject_id="p1",
                split="train",
                device="eeglab",
            )
