"""Tests for Layer 3 online pretraining pipeline, bucketed resume, and eval."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType, ProjectConfiguration

from neobert.eeg.data import CHANNEL_3D_POSITIONS
from neobert.eeg.pipeline import (
    EEGDataConfig,
    build_pretrain_dataloaders,
    run_pretraining,
)
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import DistributedChannelBucketSampler, ShardWriter
from neobert.eeg.trainer import build_trainer

ALL_NAMES = list(CHANNEL_3D_POSITIONS.keys())
CH19 = ALL_NAMES[:19]
CH32 = ALL_NAMES[:32]


def _make_eeg(n_channels: int, duration_sec: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * 256.0))
    t = np.arange(n_samples, dtype=np.float64) / 256.0
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
    sig = 25.0 * np.sin(2.0 * np.pi * 10.0 * t[None, :] + phases) + rng.normal(
        0.0, 4.0, size=(n_channels, n_samples)
    )
    return sig.astype(np.float32)


def _build_test_corpus(root_dir):
    cfg = PreprocessConfig(target_sfreq=256.0, window_seconds=5.0)
    with ShardWriter(root_dir, config=cfg) as writer:
        writer.add_record(
            _make_eeg(19, 30.0, seed=1),
            CH19,
            sfreq=256.0,
            dataset_id="tuh_tueg",
            subject_id="p1",
            split="train",
        )
        writer.add_record(
            _make_eeg(32, 20.0, seed=2),
            CH32,
            sfreq=256.0,
            dataset_id="tdbrain",
            subject_id="s1",
            split="train",
        )
        writer.add_record(
            _make_eeg(19, 15.0, seed=3),
            CH19,
            sfreq=256.0,
            dataset_id="tuh_tueg",
            subject_id="p_val",
            split="val",
        )


def _make_cfg(corpus_dir, output_dir, model_type="neobert", max_steps=4, resume=False):
    return {
        "model": {
            "model_type": model_type,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 32,
            "layer_types": ("s", "t"),
            "num_queries": 8,
        },
        "objective": {
            "depths": (1, 2),
            "predictor_size": 32,
            "jepa_weight": 1.0,
            "vicreg_weight": 0.05,
        },
        "masking": {
            "span_choices": (2, 4),
            "span_prob": 0.5,
            "channel_prob": 0.3,
            "bilateral_prob": 0.1,
            "spatial_prob": 0.1,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.4,
            "end_channel_ratio": 0.4,
        },
        "optimizer": {"lr": 1e-3, "weight_decay": 0.01},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": max(max_steps, 4),
            "final_ratio": 0.1,
        },
        "trainer": {
            "max_steps": max_steps,
            "gradient_accumulation_steps": 1,
            "grad_clip": 1.0,
            "mixed_precision": "no",
            "log_interval": 2,
            "eval_interval": 2,
            "eval_max_batches": 2,
            "save_steps": 2,
            "resume": resume,
            "seed": 7,
            "output_dir": str(output_dir),
        },
        "data": {
            "corpus_dir": str(corpus_dir),
            "bucket_batch_sizes": {0: 2, 1: 2, 2: 2, 3: 1},
            "val_batch_size": 2,
            "max_windows_per_subject": 6,
            "dataset_alpha": 0.6,
            "num_workers": 0,
            "pin_memory": False,
            "augment": {
                "coord_jitter_std": 0.002,
                "channel_dropout": 0.1,
                "scale_jitter": 0.1,
            },
        },
    }


@pytest.mark.parametrize("model_type", ["neobert", "luna"])
def test_end_to_end_layer3_pretraining_and_validation(tmp_path, model_type):
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / f"run_{model_type}"
    _build_test_corpus(corpus_dir)

    cfg = _make_cfg(corpus_dir, out_dir, model_type=model_type, max_steps=4)
    acc = Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(str(out_dir), automatic_checkpoint_naming=True),
    )
    tr = run_pretraining(cfg, accelerator=acc)
    assert tr.global_step == 4
    assert tr.last_eval_metrics
    assert "val/loss" in tr.last_eval_metrics
    assert "val/repr_eff_rank" in tr.last_eval_metrics
    assert np.isfinite(tr.last_eval_metrics["val/loss"])
    assert tr.objective.training is True


def test_bucketed_multi_epoch_and_exact_mid_epoch_resume(tmp_path):
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "run_resume"
    _build_test_corpus(corpus_dir)

    # First run: stop mid-epoch at step 2 (epoch has 5 batches: 3 in B0 + 2 in B1).
    cfg1 = _make_cfg(corpus_dir, out_dir, max_steps=2, resume=False)
    acc1 = Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(str(out_dir), automatic_checkpoint_naming=True),
    )
    tr1 = run_pretraining(cfg1, accelerator=acc1)
    assert tr1.global_step == 2
    assert tr1.epoch == 0
    assert tr1.epoch_step == 2

    # Second run: resume to step 7 (finishes epoch 0's remaining 3 batches, then advances to epoch 1).
    cfg2 = _make_cfg(corpus_dir, out_dir, max_steps=7, resume=True)
    acc2 = Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(str(out_dir), automatic_checkpoint_naming=True),
    )
    tr2 = run_pretraining(cfg2, accelerator=acc2)
    assert tr2.global_step == 7
    assert tr2.epoch >= 1


def test_bucket_sampler_skips_accelerate_double_sharding_under_deepspeed(
    tmp_path, monkeypatch
):
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "run_ds"
    _build_test_corpus(corpus_dir)

    cfg = _make_cfg(corpus_dir, out_dir, max_steps=2)
    cfg["trainer"]["save_steps"] = 0
    train_loader, _ = build_pretrain_dataloaders(cfg["data"], world_size=1, rank=0, seed=7)

    acc = Accelerator(
        cpu=True,
        mixed_precision="no",
        project_config=ProjectConfiguration(str(out_dir), automatic_checkpoint_naming=True),
    )
    prepare_arg_counts = []
    orig_prepare = acc.prepare

    def tracked_prepare(*args, **kwargs):
        prepare_arg_counts.append(len(args))
        acc.state.distributed_type = DistributedType.NO
        out = orig_prepare(*args, **kwargs)
        acc.state.distributed_type = DistributedType.DEEPSPEED
        return out

    class _FakeDSPlugin:
        deepspeed_config = {"train_micro_batch_size_per_gpu": "auto"}
        enable_msamp = False

    fake_plugin = _FakeDSPlugin()
    acc.state.distributed_type = DistributedType.DEEPSPEED
    monkeypatch.setattr(
        type(acc.state), "deepspeed_plugin", property(lambda self: fake_plugin)
    )
    acc.prepare = tracked_prepare

    tr = build_trainer(cfg, accelerator=acc)
    assert tr._prepared is False
    # Switch back to NO for actual CPU backward inside fit after prepare.
    orig_backward = acc.backward
    acc.backward = lambda loss, **kw: loss.backward()
    steps = tr.fit(train_loader)
    acc.backward = orig_backward

    assert steps == 2
    # Must call 3-arg prepare(obj, opt, sched) without wrapping bucket dataloader.
    assert prepare_arg_counts == [3]
    assert acc.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] == 2


def test_data_config_allowed_buckets_filter(tmp_path):
    corpus_dir = tmp_path / "corpus"
    _build_test_corpus(corpus_dir)

    data_cfg = EEGDataConfig(
        corpus_dir=str(corpus_dir),
        bucket_batch_sizes={0: 2, 1: 2, 2: 2, 3: 1},
        allowed_buckets=(0,),
        num_workers=0,
        pin_memory=False,
    )
    train_loader, val_loader = build_pretrain_dataloaders(data_cfg)
    assert val_loader is not None
    for batch in train_loader:
        # Bucket 0 only -> 19 channels, never 32.
        assert batch["patches"].shape[2] == 19


def _fake_bucket_dataset(spec):
    """Build a sampler-only dataset stub: ``{dataset: {subject: n_windows}}``."""
    rows, index_subject = [], {}
    for dataset_id, subjects in spec.items():
        for subject_id, n_windows in subjects.items():
            for _ in range(n_windows):
                rows.append(
                    {
                        "channel_bucket": 0,
                        "dataset_id": dataset_id,
                        "canonical_subject_id": subject_id,
                    }
                )
                index_subject[len(rows) - 1] = subject_id
    return SimpleNamespace(rows=rows), index_subject


def _subject_share(dataset, index_subject, subject, subject_alpha):
    sampler = DistributedChannelBucketSampler(
        dataset=dataset,
        bucket_batch_sizes=256,
        world_size=1,
        rank=0,
        seed=3,
        max_windows_per_subject=None,
        dataset_alpha=1.0,
        subject_alpha=subject_alpha,
        drop_last=True,
    )
    hits = total = 0
    for batch in sampler:
        for index in batch:
            hits += index_subject[int(index)] == subject
            total += 1
    return hits / max(total, 1)


def test_subject_alpha_downweights_long_recordings():
    # One ICU patient with 9x the windows of a research subject.
    dataset, index_subject = _fake_bucket_dataset(
        {"icare": {"icu_patient": 9000, "research": 1000}}
    )

    # Legacy behaviour: proportional to window count.
    assert _subject_share(dataset, index_subject, "icu_patient", 1.0) == pytest.approx(
        0.9, abs=0.02
    )
    # sqrt weighting: 9000^0.5 vs 1000^0.5 -> 75 / 25.
    assert _subject_share(dataset, index_subject, "icu_patient", 0.5) == pytest.approx(
        0.75, abs=0.02
    )


def test_subject_alpha_rejects_negative():
    with pytest.raises(ValueError):
        EEGDataConfig(corpus_dir="unused", subject_alpha=-0.1)


def test_max_hours_per_subject_resolves_through_window_length(tmp_path):
    corpus_dir = tmp_path / "corpus"
    _build_test_corpus(corpus_dir)

    def windows(max_hours):
        cfg = EEGDataConfig(
            corpus_dir=str(corpus_dir),
            max_windows_per_subject=3,
            max_hours_per_subject=max_hours,
            bucket_batch_sizes={0: 1, 1: 1, 2: 1, 3: 1},
            drop_last=False,
            num_workers=0,
            pin_memory=False,
        )
        train_loader, _ = build_pretrain_dataloaders(cfg)
        return sum(len(batch["patches"]) for batch in train_loader)

    # The fixture corpus uses 5 s windows: p1 holds 6 and s1 holds 4.
    # Legacy window cap wins when no hour budget is given.
    assert windows(None) == 6
    # 1 h == 720 windows, above both subjects, so the legacy cap is overridden
    # and every train window survives.
    assert windows(1.0) == 10
    # 5 s / 3600 h == one window per subject.
    assert windows(5.0 / 3600.0) == 2
