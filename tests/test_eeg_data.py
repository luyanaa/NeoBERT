"""Contract tests for the EEG windowing / collation pipeline."""

import math

import pytest
import torch
from accelerate import Accelerator

from neobert.eeg.data import (
    CHANNEL_3D_POSITIONS,
    EEGCollator,
    EEGRecord,
    EEGWindowDataset,
    build_dataloader,
    canonicalize_coords,
    coords_from_names,
    fft_filter,
    load_edf,
    preprocess_record,
    resample_signal,
    window_record,
)
from neobert.eeg.trainer import build_trainer

NAMES = list(CHANNEL_3D_POSITIONS)


def make_record(
    channels=4,
    seconds=2.0,
    sfreq=64.0,
    subject_id=0,
    names=None,
):
    torch.manual_seed(channels)
    names = list(names) if names is not None else NAMES[:channels]
    assert len(names) == channels
    time = torch.arange(round(seconds * sfreq), dtype=torch.float32) / sfreq
    signal = torch.stack(
        [
            torch.sin(2 * math.pi * (8 + index) * time)
            + 0.05 * torch.randn_like(time)
            for index in range(channels)
        ]
    )
    return EEGRecord(
        signal=signal,
        channel_names=names,
        sfreq=sfreq,
        subject_id=subject_id,
    )


def test_coords_from_names_aliases_and_scale():
    coords = coords_from_names(["Fp1", "Cz", "T7", "FP2"])

    assert coords.shape == (4, 4)
    assert torch.equal(coords[:, 3], torch.zeros(4))
    radius = coords[:, :3].norm(dim=-1).mean()
    assert 0.05 < radius.item() < 0.13

    with pytest.raises(ValueError, match="unknown"):
        coords_from_names(["Fp1", "XX"])
    fallback = coords_from_names(["Fp1", "XX"], strict=False)
    assert fallback.shape == (2, 4)


def test_canonicalize_coords_centres_and_preserves_time():
    raw = torch.tensor(
        [[0.1, 0.2, 0.3, 1.0], [-0.1, -0.2, 0.3, 2.0]]
    )

    coords = canonicalize_coords(raw)

    assert coords.shape == (2, 4)
    torch.testing.assert_close(coords[:, 3], torch.tensor([1.0, 2.0]))
    assert abs(coords[:, :3].norm(dim=-1).mean().item() - 0.09) < 1e-5


def test_fft_filter_passes_alpha_and_blocks_high_frequency():
    sfreq = 256.0
    time = torch.arange(10 * 256, dtype=torch.float32) / sfreq
    alpha = torch.sin(2 * math.pi * 10 * time)
    high = torch.sin(2 * math.pi * 60 * time)
    signal = torch.stack([alpha, high, alpha + high])

    filtered = fft_filter(signal, sfreq, low=0.5, high=45.0, notch=(50, 60))

    assert filtered[0].std() > 0.5
    assert filtered[1].std() < 0.05


def test_resample_signal_length():
    signal = torch.randn(2, 500)
    out = resample_signal(signal, 500.0, 256.0)
    assert out.shape == (2, 256)


def test_preprocess_record_normalises_per_channel():
    record = make_record(channels=4, seconds=2.0, sfreq=128.0)

    out = preprocess_record(record, target_sfreq=64.0)

    assert out.sfreq == 64.0
    assert out.signal.shape == (4, 128)
    torch.testing.assert_close(
        out.signal.mean(dim=-1), torch.zeros(4), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        out.signal.std(dim=-1), torch.ones(4), atol=1e-4, rtol=1e-4
    )


def test_window_record_patches_and_time_coordinates():
    record = make_record(channels=4, seconds=2.0, sfreq=64.0)

    sample = window_record(record, 0, 64, 64, 8, 4)

    assert sample["patches"].shape == (15, 4, 8)
    assert sample["coords"].shape == (15, 4, 4)
    assert sample["valid"].shape == (15, 4)
    torch.testing.assert_close(sample["patches"][0], record.signal[:, :8])
    torch.testing.assert_close(sample["patches"][1], record.signal[:, 4:12])
    times = sample["coords"][..., 3]
    assert times.min() < 0 < times.max()


def test_collator_pads_variable_channels():
    short = window_record(
        make_record(channels=4, seconds=2.0, sfreq=64.0), 0, 64, 64, 8, 4
    )
    long = window_record(
        make_record(channels=6, seconds=2.0, sfreq=64.0), 0, 64, 64, 8, 4
    )

    batch = EEGCollator()([short, long])

    assert batch["patches"].shape == (2, 15, 6, 8)
    assert batch["valid"][0, :, 4:].sum() == 0
    assert batch["valid"][1].all()
    assert batch["coords"][0, :, 4:].abs().sum() == 0


def test_dataset_length_and_indexing():
    records = [
        make_record(channels=4, seconds=2.0, sfreq=64.0, subject_id=0),
        make_record(channels=6, seconds=2.0, sfreq=64.0, subject_id=1),
    ]
    dataset = EEGWindowDataset(
        records,
        window_seconds=1.0,
        window_stride_seconds=1.0,
        patch_samples=8,
        patch_stride=4,
        target_sfreq=64.0,
    )

    assert len(dataset) == 4
    assert dataset[0]["patches"].shape == (15, 4, 8)
    assert dataset[1]["patches"].shape == (15, 4, 8)
    assert dataset[2]["patches"].shape == (15, 6, 8)
    assert dataset[0]["subject_id"] == 0
    assert dataset[2]["subject_id"] == 1


def test_dataset_requires_target_sfreq_without_preprocessing():
    record = make_record(channels=4, seconds=1.0, sfreq=128.0)

    with pytest.raises(ValueError, match="preprocess=False"):
        EEGWindowDataset(
            [record],
            target_sfreq=64.0,
            preprocess=False,
            window_seconds=1.0,
            patch_samples=8,
            patch_stride=4,
        )


def test_load_edf_reports_missing_mne():
    try:
        import mne  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="mne"):
            load_edf("missing.edf")
    else:
        pytest.skip("mne is installed in this environment")


def test_end_to_end_data_to_trainer(tmp_path):
    records = [
        make_record(4, 1.0, 64.0, subject_id=0, names=NAMES[:4]),
        make_record(6, 1.0, 64.0, subject_id=1, names=NAMES[:6]),
        make_record(19, 1.0, 64.0, subject_id=2, names=NAMES[:19]),
    ]
    loader = build_dataloader(
        records,
        batch_size=3,
        shuffle=False,
        num_workers=0,
        window_seconds=1.0,
        window_stride_seconds=1.0,
        patch_samples=8,
        patch_stride=4,
        target_sfreq=64.0,
    )

    cfg = {
        "model": {
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "patch_len": 8,
        },
        "objective": {"depths": [1, 2, 3], "predictor_size": 8},
        "masking": {
            "span_choices": [2],
            "span_prob": 0.0,
            "channel_prob": 1.0,
            "bilateral_prob": 0.0,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.5,
            "end_channel_ratio": 0.5,
        },
        "trainer": {
            "max_steps": 1,
            "output_dir": str(tmp_path),
            "gradient_accumulation_steps": 1,
            "save_steps": 0,
        },
        "optimizer": {"lr": 1e-2},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": 10,
        },
    }
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=1, mixed_precision="no"
    )

    trainer = build_trainer(cfg, accelerator)
    steps = trainer.fit(loader)

    assert steps == 1
    assert trainer.last_loss is not None
    assert torch.isfinite(trainer.last_loss)
    assert trainer.last_mask.shape == (3, 15, 19)
    assert trainer.last_mask[0, :, 4:].sum() == 0
    assert trainer.last_mask[1, :, 6:].sum() == 0
    assert trainer.last_mask[2].any()


def test_robust_clamp_asinh_preprocessing():
    record = make_record(channels=2, seconds=2.0, sfreq=64.0)
    record.signal[0, 10] = 1e4  # movement/EMG-like outlier

    out = preprocess_record(
        record,
        target_sfreq=64.0,
        normalization="robust",
        clamp=5.0,
        asinh=True,
    )

    assert torch.isfinite(out.signal).all()
    assert out.signal.abs().max() <= 2.32  # asinh(5) ~= 2.312
    assert out.signal.median().abs() < 0.2


def test_preprocess_record_rejects_bad_normalization():
    with pytest.raises(ValueError, match="normalization"):
        preprocess_record(make_record(channels=2), normalization="bad")


def test_window_record_supports_quarter_second_patches():
    record = make_record(channels=4, seconds=4.0, sfreq=64.0)

    sample = window_record(record, 0, 256, 256, 64, 64)

    assert sample["patches"].shape == (4, 4, 64)
    assert sample["coords"].shape == (4, 4, 4)
    assert sample["valid"].shape == (4, 4)


def test_10_10_and_10_05_electrodes_resolve_symmetrically():
    names = [
        "Fpz", "AF7", "AF3", "AFz", "AF4", "AF8",
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
        "PO7", "PO3", "POz", "PO4", "PO8", "Oz", "Iz", "M1", "M2",
    ]
    coords = coords_from_names(names)
    assert coords.shape == (len(names), 4)
    assert torch.isfinite(coords).all()
    assert len(CHANNEL_3D_POSITIONS) >= 85


def test_eeg_augment_preserves_invariants():
    from neobert.eeg.data import EEGAugment

    sample = window_record(
        make_record(channels=6, seconds=2.0, sfreq=64.0), 0, 64, 64, 8, 4
    )
    aug = EEGAugment(
        coord_jitter_std=0.005,
        channel_dropout=0.5,
        scale_jitter=0.2,
        sign_flip_prob=0.5,
    )
    out = aug(sample, generator=torch.Generator().manual_seed(0))

    assert out["patches"].shape == sample["patches"].shape
    assert out["coords"].shape == sample["coords"].shape
    # At least one channel always remains valid, and time axis is untouched.
    assert out["valid"].any()
    torch.testing.assert_close(out["coords"][..., 3], sample["coords"][..., 3])
    assert not torch.allclose(out["coords"][..., :3], sample["coords"][..., :3])


def test_template_coords_are_invariant_across_montages():
    single = coords_from_names(["C3"])[0]
    small = coords_from_names(["Fp1", "C3", "Cz", "O1"])[1]
    full = coords_from_names(NAMES)
    c3_idx = NAMES.index("C3")

    torch.testing.assert_close(single, small, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(single, full[c3_idx], atol=1e-6, rtol=1e-6)


def test_default_non_overlapping_patches_are_sample_disjoint():
    record = make_record(channels=4, seconds=5.0, sfreq=256.0)
    dataset = EEGWindowDataset([record], target_sfreq=256.0, preprocess=False)
    assert dataset.patch_samples == 32
    assert dataset.patch_stride == 32

    # Verify target sample indices and visible sample indices never overlap.
    sample = dataset[0]
    times = sample["patches"].shape[0]
    masked_t = {1, 5, 10}
    target_samples = {
        t * dataset.patch_stride + offset
        for t in masked_t
        for offset in range(dataset.patch_samples)
    }
    visible_samples = {
        t * dataset.patch_stride + offset
        for t in range(times)
        if t not in masked_t
        for offset in range(dataset.patch_samples)
    }
    assert target_samples.isdisjoint(visible_samples)


def test_split_by_subject_prevents_subject_leakage():
    from neobert.eeg.data import split_by_subject

    records = [
        make_record(channels=4, seconds=1.0, sfreq=64.0, subject_id=sid)
        for sid in range(10)
        for _ in range(2)
    ]
    train_r, val_r, test_r = split_by_subject(
        records, val_fraction=0.2, test_fraction=0.2, seed=0
    )
    train_s = {r.subject_id for r in train_r}
    val_s = {r.subject_id for r in val_r}
    test_s = {r.subject_id for r in test_r}
    assert train_s and val_s and test_s
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)
    assert len(train_r) + len(val_r) + len(test_r) == len(records)

    with pytest.raises(ValueError, match="subject_id"):
        split_by_subject([make_record(subject_id=-1)])


def test_collator_keeps_partial_stimulus_targets():
    with_target = window_record(
        make_record(channels=4, seconds=2.0, sfreq=64.0), 0, 64, 64, 8, 4
    )
    with_target["stimulus"] = torch.arange(6, dtype=torch.float32)
    without_target = window_record(
        make_record(channels=4, seconds=2.0, sfreq=64.0), 1, 64, 64, 8, 4
    )

    batch = EEGCollator()([with_target, without_target])

    assert batch["stimulus"].shape == (2, 6)
    assert batch["stimulus_valid"].tolist() == [True, False]
    assert batch["stimulus"][0].tolist() == pytest.approx([0, 1, 2, 3, 4, 5])
    # Missing rows stay zero so the objective can skip them by mask.
    assert batch["stimulus"][1].abs().sum() == 0

    # A batch with no stimulus at all must not invent keys.
    plain = EEGCollator()([without_target, without_target])
    assert "stimulus" not in plain
