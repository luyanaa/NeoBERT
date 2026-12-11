"""Layer 3 online pretraining pipeline: config -> sharded loaders -> EEGTrainer.

Bridges the Layer 2 sharded corpus (:mod:`neobert.eeg.shards`) to
:class:`neobert.eeg.trainer.EEGTrainer` under single-node 1-8 GPU DeepSpeed
ZeRO-2, DDP, MPS, or CPU:

- Parses the ``data:`` configuration block into :class:`EEGDataConfig`.
- Verifies manifest SHA-256 integrity on rank 0 before launching workers.
- Constructs synchronized channel-bucket training and validation DataLoaders
  with online augmentations applied strictly to the training split.
- Orchestrates end-to-end pretraining via :func:`run_pretraining`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
import torch
from torch.utils.data import DataLoader

from .data import EEGAugment, EEGCollator
from .shards import (
    DistributedChannelBucketSampler,
    ShardedEEGDataset,
    verify_shard_corpus,
)
from .trainer import EEGTrainer, build_trainer

__all__ = [
    "EEGDataConfig",
    "build_pretrain_dataloaders",
    "run_pretraining",
]


def _default_bucket_batch_sizes() -> Dict[int, int]:
    return {0: 16, 1: 12, 2: 8, 3: 4}


@dataclass
class EEGDataConfig:
    """Online data loading and augmentation config for Layer 3 pretraining."""

    corpus_dir: str
    patch_samples: int = 32
    patch_stride: int = 32
    normalization: str = "robust"
    clamp: Optional[float] = 10.0
    asinh: bool = False
    bucket_batch_sizes: Dict[int, int] = field(
        default_factory=_default_bucket_batch_sizes
    )
    val_batch_size: int = 8
    max_windows_per_subject: Optional[int] = 1440
    # Per-subject budget expressed in EEG hours.  Takes precedence over
    # ``max_windows_per_subject`` because the window count is geometry
    # dependent: 1440 windows is 2 h at a 5 s window but 6 h at a 15 s window,
    # so an unqualified window cap silently changes the sampling distribution
    # whenever the window length moves.
    max_hours_per_subject: Optional[float] = None
    dataset_alpha: float = 0.6
    subject_alpha: float = 1.0
    allowed_buckets: Optional[Tuple[int, ...]] = None
    drop_last: bool = True
    num_workers: int = 4
    pin_memory: Optional[bool] = None
    prefetch_factor: int = 2
    verify_manifest: bool = True
    coord_jitter_std: float = 0.0
    channel_dropout: float = 0.0
    scale_jitter: float = 0.0
    sign_flip_prob: float = 0.0

    def __post_init__(self) -> None:
        if not self.corpus_dir:
            raise ValueError("corpus_dir must be a non-empty path")
        if isinstance(self.bucket_batch_sizes, int):
            self.bucket_batch_sizes = {
                b: int(self.bucket_batch_sizes) for b in range(4)
            }
        else:
            raw = {int(k): int(v) for k, v in dict(self.bucket_batch_sizes).items()}
            self.bucket_batch_sizes = {b: int(raw.get(b, 8)) for b in range(4)}
        if self.allowed_buckets is not None:
            self.allowed_buckets = tuple(int(b) for b in self.allowed_buckets)
        if self.val_batch_size < 1:
            raise ValueError("val_batch_size must be >= 1")
        if self.max_hours_per_subject is not None and self.max_hours_per_subject <= 0:
            raise ValueError("max_hours_per_subject must be positive or None")
        if self.subject_alpha < 0.0:
            raise ValueError("subject_alpha must be >= 0")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "EEGDataConfig":
        raw = dict(cfg)
        aug = raw.pop("augment", None)
        if isinstance(aug, Mapping):
            for key in (
                "coord_jitter_std",
                "channel_dropout",
                "scale_jitter",
                "sign_flip_prob",
            ):
                if key in aug and key not in raw:
                    raw[key] = aug[key]
        return cls(**raw)

    def build_augment(self) -> Optional[EEGAugment]:
        if (
            self.coord_jitter_std > 0.0
            or self.channel_dropout > 0.0
            or self.scale_jitter > 0.0
            or self.sign_flip_prob > 0.0
        ):
            return EEGAugment(
                coord_jitter_std=self.coord_jitter_std,
                channel_dropout=self.channel_dropout,
                scale_jitter=self.scale_jitter,
                sign_flip_prob=self.sign_flip_prob,
            )
        return None


def _resolve_subject_cap(
    cfg: EEGDataConfig, dataset: ShardedEEGDataset
) -> Optional[int]:
    """Turn the configured per-subject budget into a window count.

    ``max_hours_per_subject`` is the geometry-independent knob and wins when
    both are set; ``max_windows_per_subject`` is the legacy escape hatch.
    """
    if cfg.max_hours_per_subject is None:
        return cfg.max_windows_per_subject
    window_seconds = float(dataset.window_samples) / float(dataset.sfreq)
    if window_seconds <= 0:
        raise ValueError("cannot resolve max_hours_per_subject: corpus has no window length")
    return max(1, int(round(cfg.max_hours_per_subject * 3600.0 / window_seconds)))


def build_pretrain_dataloaders(
    data_cfg: EEGDataConfig | Mapping[str, Any],
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build synchronized bucketed ``(train_loader, val_loader)`` from Layer 2 shards.

    Validation receives no augmentation, no per-subject capping, and
    ``dataset_alpha = 1.0`` so validation metrics reflect the true held-out
    subject distribution. Returns ``val_loader = None`` if the corpus has no
    ``val`` rows.
    """
    cfg = (
        data_cfg
        if isinstance(data_cfg, EEGDataConfig)
        else EEGDataConfig.from_mapping(data_cfg)
    )
    if cfg.verify_manifest and rank == 0:
        verify_shard_corpus(cfg.corpus_dir)

    pin_memory = (
        torch.cuda.is_available() if cfg.pin_memory is None else bool(cfg.pin_memory)
    )
    train_dataset = ShardedEEGDataset(
        root_dir=cfg.corpus_dir,
        split="train",
        patch_samples=cfg.patch_samples,
        patch_stride=cfg.patch_stride,
        normalization=cfg.normalization,
        clamp=cfg.clamp,
        asinh=cfg.asinh,
        augment=cfg.build_augment(),
        verify=False,
    )
    train_sampler = DistributedChannelBucketSampler(
        dataset=train_dataset,
        bucket_batch_sizes=cfg.bucket_batch_sizes,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=_resolve_subject_cap(cfg, train_dataset),
        dataset_alpha=cfg.dataset_alpha,
        subject_alpha=cfg.subject_alpha,
        drop_last=cfg.drop_last,
        allowed_buckets=cfg.allowed_buckets,
    )
    train_kwargs: Dict[str, Any] = {
        "batch_sampler": train_sampler,
        "collate_fn": EEGCollator(),
        "num_workers": cfg.num_workers,
        "persistent_workers": cfg.num_workers > 0,
        "pin_memory": pin_memory,
    }
    if cfg.num_workers > 0:
        train_kwargs["prefetch_factor"] = cfg.prefetch_factor
    train_loader = DataLoader(train_dataset, **train_kwargs)

    val_dataset = ShardedEEGDataset(
        root_dir=cfg.corpus_dir,
        split="val",
        patch_samples=cfg.patch_samples,
        patch_stride=cfg.patch_stride,
        normalization=cfg.normalization,
        clamp=cfg.clamp,
        asinh=cfg.asinh,
        augment=None,
        verify=False,
    )
    if len(val_dataset) == 0:
        return train_loader, None

    val_sampler = DistributedChannelBucketSampler(
        dataset=val_dataset,
        bucket_batch_sizes=cfg.val_batch_size,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=None,
        dataset_alpha=1.0,
        drop_last=False,
        allowed_buckets=cfg.allowed_buckets,
    )
    val_kwargs: Dict[str, Any] = {
        "batch_sampler": val_sampler,
        "collate_fn": EEGCollator(),
        "num_workers": cfg.num_workers,
        "persistent_workers": cfg.num_workers > 0,
        "pin_memory": pin_memory,
    }
    if cfg.num_workers > 0:
        val_kwargs["prefetch_factor"] = cfg.prefetch_factor
    val_loader = DataLoader(val_dataset, **val_kwargs)
    return train_loader, val_loader


def _get_section(cfg: Any, key: str) -> Mapping[str, Any]:
    if isinstance(cfg, Mapping):
        return cfg[key]
    return getattr(cfg, key)


def run_pretraining(
    cfg: Any,
    accelerator: Optional[Accelerator] = None,
    initial_state_hook: Optional[Any] = None,
) -> EEGTrainer:
    """End-to-end Layer 2 -> Layer 3 pretraining entry point."""
    trainer_cfg = dict(_get_section(cfg, "trainer"))
    data_cfg = EEGDataConfig.from_mapping(_get_section(cfg, "data"))

    if accelerator is None:
        output_dir = trainer_cfg.get("output_dir", "logs/eeg")
        requested_precision = trainer_cfg.get("mixed_precision", "no")
        if (
            str(requested_precision).lower() == "fp16"
            and torch.backends.mps.is_available()
            and not torch.cuda.is_available()
        ):
            requested_precision = "no"
        project_config = ProjectConfiguration(
            output_dir,
            automatic_checkpoint_naming=True,
            total_limit=trainer_cfg.get("max_checkpoints", 3),
        )
        accelerator = Accelerator(
            gradient_accumulation_steps=trainer_cfg.get(
                "gradient_accumulation_steps", 1
            ),
            mixed_precision=requested_precision,
            log_with=trainer_cfg.get("log_with"),
            step_scheduler_with_optimizer=False,
            project_config=project_config,
        )

    seed = int(trainer_cfg.get("seed", 0))
    train_loader, val_loader = build_pretrain_dataloaders(
        data_cfg,
        world_size=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=seed,
    )
    accelerator.wait_for_everyone()

    eeg_trainer = build_trainer(
        cfg, accelerator=accelerator, initial_state_hook=initial_state_hook
    )
    eeg_trainer.fit(train_loader, val_dataloader=val_loader)
    return eeg_trainer
