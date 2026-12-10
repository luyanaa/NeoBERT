"""Offline sharded EEG corpus writer, verifier, memmap dataset & bucket sampler.

Implements the Layer 2 storage contract defined in ``EEG-Datasets.md`` Section F:

- **Channel-bucketed flat binary shards** (``shards/B{0..3}_00000.bin``):
  64-byte aligned ``int16`` arrays of shape ``(C, window_samples)`` with
  recording-level microvolt scale (``max_abs_uv / 32767.0``).
- **Manifest & recording metadata** (``manifest.parquet`` +
  ``recordings.parquet``, with automatic ``.jsonl`` fallback if ``pyarrow`` is
  unavailable), ``splits.json``, and ``build_meta.json`` with SHA-256 digests.
- **Anti-leakage governance**: rejects frozen held-out datasets and held-out
  patient IDs from the ``train`` split and asserts zero subject overlap between
  ``train`` and ``val`` at finalization and load time.
- **Zero-copy worker-safe dataset** (:class:`ShardedEEGDataset`) outputting the
  exact ``{"patches", "coords", "valid", "subject_id", "dataset_id"}`` dict
  expected by :class:`neobert.eeg.data.EEGCollator` and
  :class:`neobert.eeg.trainer.EEGTrainer`.
- **DeepSpeed-synchronized bucket sampler**
  (:class:`DistributedChannelBucketSampler`): keeps every rank on the same
  channel bucket ``B0..B3`` at each global step, enforces per-subject window
  caps and temperature-scaled dataset balancing (``N_d^alpha``), and supports
  exact deterministic mid-epoch resume via ``set_epoch`` / ``set_step_offset``.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .data import EEGAugment, EEGCollator, canonicalize_coords, coords_from_names
from .preprocess import (
    DEFAULT_HELD_OUT_DATASETS,
    DEVICE_TO_ID,
    DEVICES,
    ID_TO_DEVICE,
    ID_TO_REFERENCE,
    REFERENCE_TO_ID,
    PreprocessConfig,
    WindowQCResult,
    channel_bucket_id,
    pack_valid_mask,
    preprocess_and_qc,
    unpack_valid_mask,
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _HAS_PYARROW = True
except ImportError:  # pragma: no cover - optional fallback
    pa = None
    pq = None
    _HAS_PYARROW = False

__all__ = [
    "SPLIT_TO_ID",
    "ID_TO_SPLIT",
    "ShardWriter",
    "verify_shard_corpus",
    "ShardedEEGDataset",
    "DistributedChannelBucketSampler",
    "build_sharded_dataloader",
]

SPLIT_TO_ID: Dict[str, int] = {"train": 0, "val": 1, "heldout_excluded": 2}
ID_TO_SPLIT: Dict[int, str] = {v: k for k, v in SPLIT_TO_ID.items()}
_ALIGN_BYTES = 64


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_table(rows: List[Dict[str, Any]], path: Path, fmt: str) -> None:
    if fmt == "parquet":
        if not _HAS_PYARROW:
            raise ImportError("pyarrow is required for parquet manifest format")
        if rows:
            table = pa.Table.from_pylist(rows)
        else:
            table = pa.table({})
        pq.write_table(table, path)
    elif fmt == "jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
    else:
        raise ValueError(f"unsupported manifest format: {fmt!r}")


def _read_table(path: Path, fmt: str) -> List[Dict[str, Any]]:
    if fmt == "parquet":
        if not _HAS_PYARROW:
            raise ImportError("pyarrow is required to read parquet manifests")
        table = pq.read_table(path)
        if table.num_rows == 0:
            return []
        return table.to_pylist()
    if fmt == "jsonl":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    raise ValueError(f"unsupported manifest format: {fmt!r}")


class ShardWriter:
    """Write preprocessed EEG windows into bucketed int16 shards + manifest."""

    def __init__(
        self,
        root_dir: Union[str, Path],
        config: Optional[PreprocessConfig] = None,
        max_shard_bytes: int = 2 * 1024**3,
        manifest_format: Optional[str] = None,
        heldout_datasets: Optional[AbstractSet[str]] = None,
        heldout_subject_ids: Optional[AbstractSet[str]] = None,
        skip_heldout: bool = False,
    ) -> None:
        if max_shard_bytes < _ALIGN_BYTES:
            raise ValueError("max_shard_bytes must be >= 64")
        self.root_dir = Path(root_dir)
        self.shards_dir = self.root_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PreprocessConfig()
        self.max_shard_bytes = int(max_shard_bytes)

        if manifest_format is None:
            manifest_format = "parquet" if _HAS_PYARROW else "jsonl"
        if manifest_format not in ("parquet", "jsonl"):
            raise ValueError("manifest_format must be 'parquet' or 'jsonl'")
        if manifest_format == "parquet" and not _HAS_PYARROW:
            raise ImportError("pyarrow is required when manifest_format='parquet'")
        self.manifest_format = manifest_format

        ds_set = (
            DEFAULT_HELD_OUT_DATASETS
            if heldout_datasets is None
            else heldout_datasets
        )
        self.heldout_datasets = frozenset(d.strip().lower() for d in ds_set)
        self.heldout_subject_ids = frozenset(
            s.strip() for s in (heldout_subject_ids or ())
        )
        self.skip_heldout = bool(skip_heldout)

        self._shard_handles: Dict[int, Any] = {}
        self._shard_indices: Dict[int, int] = defaultdict(int)
        self._shard_offsets: Dict[int, int] = defaultdict(int)
        self._shard_relpaths: Dict[int, str] = {}

        self._recordings: List[Dict[str, Any]] = []
        self._manifest: List[Dict[str, Any]] = []
        self._dataset_to_idx: Dict[str, int] = {}
        self._subject_to_idx: Dict[str, int] = {}
        self._train_subjects: set[str] = set()
        self._val_subjects: set[str] = set()
        self._next_recording_id = 0
        self._next_window_uid = 0
        self._finalized = False

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()
        else:
            self._close_handles()

    def _close_handles(self) -> None:
        for handle in self._shard_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._shard_handles.clear()

    def _open_or_rotate_shard(self, bucket: int, needed_bytes: int) -> Tuple[Any, str, int]:
        handle = self._shard_handles.get(bucket)
        offset = self._shard_offsets[bucket]
        if handle is not None and offset > 0 and offset + needed_bytes > self.max_shard_bytes:
            handle.close()
            self._shard_handles.pop(bucket, None)
            self._shard_indices[bucket] += 1
            self._shard_offsets[bucket] = 0
            handle = None
            offset = 0

        if handle is None:
            idx = self._shard_indices[bucket]
            relpath = f"shards/B{bucket}_{idx:05d}.bin"
            path = self.root_dir / relpath
            handle = path.open("wb")
            self._shard_handles[bucket] = handle
            self._shard_relpaths[bucket] = relpath
            self._shard_offsets[bucket] = 0
            offset = 0

        # Enforce 64-byte alignment for clean memmap reads.
        pad = (-offset) % _ALIGN_BYTES
        if pad:
            handle.write(b"\x00" * pad)
            offset += pad
            self._shard_offsets[bucket] = offset

        return handle, self._shard_relpaths[bucket], offset

    def add_record(
        self,
        signal: Optional[Union[np.ndarray, torch.Tensor]],
        channel_names: Sequence[str],
        sfreq: float,
        dataset_id: str,
        subject_id: str,
        session_id: str = "ses-01",
        split: str = "train",
        reference_type: str = "average",
        coords: Optional[Union[np.ndarray, torch.Tensor]] = None,
        canonical_subject_id: Optional[str] = None,
        qc_result: Optional[WindowQCResult] = None,
        device: str = "eeg",
    ) -> int:
        """Preprocess (if needed) and append all QC-passing windows of one record.

        Returns the number of QC-passing windows written.
        """
        if self._finalized:
            raise RuntimeError("ShardWriter has already been finalized")
        if split not in SPLIT_TO_ID:
            raise ValueError(f"split must be one of {tuple(SPLIT_TO_ID)}, got {split!r}")
        if reference_type not in REFERENCE_TO_ID:
            raise ValueError(
                f"reference_type must be one of {tuple(REFERENCE_TO_ID)}, got {reference_type!r}"
            )
        device_clean = str(device).strip().lower()
        if device_clean not in DEVICE_TO_ID:
            raise ValueError(
                f"device must be one of {DEVICES}, got {device!r}"
            )

        ds_clean = str(dataset_id).strip()
        ds_lower = ds_clean.lower()
        subj_clean = str(subject_id).strip()
        canon_subj = (
            str(canonical_subject_id).strip()
            if canonical_subject_id is not None
            else f"{ds_lower}:{subj_clean}"
        )

        # Anti-leakage guard on train split.
        is_heldout = (
            ds_lower in self.heldout_datasets
            or canon_subj in self.heldout_subject_ids
            or subj_clean in self.heldout_subject_ids
        )
        if is_heldout and split == "train":
            if self.skip_heldout:
                return 0
            raise ValueError(
                f"Held-out dataset/subject ({ds_clean!r}, {canon_subj!r}) cannot be "
                "added to split='train'. Use split='heldout_excluded' or skip_heldout=True."
            )

        if split == "heldout_excluded":
            return 0

        if split == "train" and canon_subj in self._val_subjects:
            raise ValueError(
                f"Subject leakage detected: {canon_subj!r} already exists in 'val' split"
            )
        if split == "val" and canon_subj in self._train_subjects:
            raise ValueError(
                f"Subject leakage detected: {canon_subj!r} already exists in 'train' split"
            )

        if qc_result is None:
            if signal is None:
                raise ValueError("either signal or qc_result must be provided")
            qc_result = preprocess_and_qc(
                signal=signal,
                sfreq=sfreq,
                reference_type=reference_type,
                config=self.config,
            )

        n_channels = len(channel_names)
        if qc_result.signal_uv.shape[0] != n_channels:
            raise ValueError("channel_names length must match signal channels")

        passing = np.nonzero(qc_result.window_pass)[0]
        if passing.size == 0:
            return 0

        if coords is None:
            coords_t = coords_from_names(channel_names, strict=True, normalize=False)
        else:
            coords_t = canonicalize_coords(
                torch.as_tensor(coords, dtype=torch.float32), normalize=False
            )
            if coords_t.shape[0] != n_channels:
                raise ValueError("coords channels must match channel_names")

        bucket = channel_bucket_id(n_channels)
        dataset_idx = self._dataset_to_idx.setdefault(ds_lower, len(self._dataset_to_idx))
        subject_idx = self._subject_to_idx.setdefault(canon_subj, len(self._subject_to_idx))
        recording_id = self._next_recording_id
        self._next_recording_id += 1

        if split == "train":
            self._train_subjects.add(canon_subj)
        elif split == "val":
            self._val_subjects.add(canon_subj)

        scale_uv_per_lsb = float(self.config.max_abs_uv) / 32767.0
        inv_scale = 32767.0 / float(self.config.max_abs_uv)
        win_samples = self.config.window_samples
        ref_id = REFERENCE_TO_ID[reference_type]
        split_id = SPLIT_TO_ID[split]

        self._recordings.append(
            {
                "recording_id": recording_id,
                "dataset_id": ds_lower,
                "dataset_index": dataset_idx,
                "subject_id": subj_clean,
                "canonical_subject_id": canon_subj,
                "subject_index": subject_idx,
                "session_id": str(session_id),
                "n_channels": n_channels,
                "channel_bucket": bucket,
                "reference_type": ref_id,
                "sfreq": float(qc_result.sfreq),
                "channel_names_json": json.dumps(list(channel_names)),
                "coords_flat_json": json.dumps(
                    coords_t[:, :3].reshape(-1).tolist()
                ),
                "channel_median_json": json.dumps(qc_result.channel_median.tolist()),
                "channel_iqr_json": json.dumps(qc_result.channel_iqr.tolist()),
                "channel_log_rms_json": json.dumps(qc_result.channel_log_rms.tolist()),
                "scale_uv_per_lsb": scale_uv_per_lsb,
                "device": DEVICE_TO_ID[device_clean],
                "split": split_id,
            }
        )

        written = 0
        for w_idx in passing:
            start = int(qc_result.window_starts[w_idx])
            seg = qc_result.signal_uv[:, start : start + win_samples]
            quant = np.clip(np.rint(seg * inv_scale), -32767, 32767).astype(
                np.int16, copy=False
            )
            raw_bytes = np.ascontiguousarray(quant).tobytes()
            handle, relpath, byte_offset = self._open_or_rotate_shard(
                bucket, len(raw_bytes)
            )
            handle.write(raw_bytes)
            self._shard_offsets[bucket] = byte_offset + len(raw_bytes)

            mask_hex = pack_valid_mask(qc_result.channel_window_valid[w_idx]).hex()
            self._manifest.append(
                {
                    "window_uid": self._next_window_uid,
                    "recording_id": recording_id,
                    "dataset_id": ds_lower,
                    "dataset_index": dataset_idx,
                    "canonical_subject_id": canon_subj,
                    "subject_index": subject_idx,
                    "shard_relpath": relpath,
                    "byte_offset": byte_offset,
                    "n_channels": n_channels,
                    "window_samples": win_samples,
                    "channel_bucket": bucket,
                    "valid_mask_hex": mask_hex,
                    "reference_type": ref_id,
                    "split": split_id,
                }
            )
            self._next_window_uid += 1
            written += 1

        return written

    def finalize(self) -> Dict[str, Any]:
        """Flush shards, assert split invariants, and write manifests + hashes."""
        if self._finalized:
            raise RuntimeError("ShardWriter has already been finalized")
        self._close_handles()

        overlap = self._train_subjects & self._val_subjects
        if overlap:
            raise ValueError(
                f"Subject leakage between train and val splits: {sorted(overlap)[:5]}"
            )

        ext = "parquet" if self.manifest_format == "parquet" else "jsonl"
        manifest_path = self.root_dir / f"manifest.{ext}"
        recordings_path = self.root_dir / f"recordings.{ext}"
        splits_path = self.root_dir / "splits.json"
        meta_path = self.root_dir / "build_meta.json"

        _write_table(self._manifest, manifest_path, self.manifest_format)
        _write_table(self._recordings, recordings_path, self.manifest_format)

        splits_payload = {
            "train_subjects": sorted(self._train_subjects),
            "val_subjects": sorted(self._val_subjects),
            "heldout_datasets": sorted(self.heldout_datasets),
            "heldout_subject_ids": sorted(self.heldout_subject_ids),
        }
        splits_path.write_text(
            json.dumps(splits_payload, indent=2, sort_keys=True), encoding="utf-8"
        )

        bucket_counts = {str(b): 0 for b in range(4)}
        split_counts = {"train": 0, "val": 0}
        for row in self._manifest:
            bucket_counts[str(row["channel_bucket"])] += 1
            split_name = ID_TO_SPLIT[int(row["split"])]
            if split_name in split_counts:
                split_counts[split_name] += 1

        meta = {
            "version": "layer2_v1",
            "manifest_format": self.manifest_format,
            "manifest_file": manifest_path.name,
            "recordings_file": recordings_path.name,
            "splits_file": splits_path.name,
            "target_sfreq": float(self.config.target_sfreq),
            "window_seconds": float(self.config.window_seconds),
            "window_samples": int(self.config.window_samples),
            "max_abs_uv": float(self.config.max_abs_uv),
            "manifest_sha256": _sha256_file(manifest_path),
            "recordings_sha256": _sha256_file(recordings_path),
            "splits_sha256": _sha256_file(splits_path),
            "counts": {
                "recordings": len(self._recordings),
                "windows": len(self._manifest),
                "by_bucket": bucket_counts,
                "by_split": split_counts,
            },
        }
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        self._finalized = True
        return meta


def verify_shard_corpus(root_dir: Union[str, Path]) -> Dict[str, Any]:
    """Verify SHA-256 digests, held-out exclusions, subject splits, and shards."""
    root = Path(root_dir)
    meta_path = root / "build_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing build_meta.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    fmt = meta["manifest_format"]
    manifest_path = root / meta["manifest_file"]
    recordings_path = root / meta["recordings_file"]
    splits_path = root / meta["splits_file"]

    for key, path in (
        ("manifest_sha256", manifest_path),
        ("recordings_sha256", recordings_path),
        ("splits_sha256", splits_path),
    ):
        actual = _sha256_file(path)
        if actual != meta[key]:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected {meta[key]}, got {actual}"
            )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_set = set(splits["train_subjects"])
    val_set = set(splits["val_subjects"])
    if train_set & val_set:
        raise ValueError("train_subjects and val_subjects overlap in splits.json")

    heldout_ds = set(splits.get("heldout_datasets", []))
    heldout_subj = set(splits.get("heldout_subject_ids", []))

    manifest_rows = _read_table(manifest_path, fmt)
    shard_sizes: Dict[str, int] = {}
    for row in manifest_rows:
        if int(row["split"]) == SPLIT_TO_ID["train"]:
            if row["dataset_id"] in heldout_ds:
                raise ValueError(
                    f"held-out dataset {row['dataset_id']!r} found in train manifest"
                )
            if row["canonical_subject_id"] in heldout_subj:
                raise ValueError(
                    f"held-out subject {row['canonical_subject_id']!r} found in train manifest"
                )
        rel = row["shard_relpath"]
        if rel not in shard_sizes:
            shard_path = root / rel
            if not shard_path.is_file():
                raise FileNotFoundError(f"missing shard file: {shard_path}")
            shard_sizes[rel] = shard_path.stat().st_size
        end_byte = (
            int(row["byte_offset"])
            + int(row["n_channels"]) * int(row["window_samples"]) * 2
        )
        if end_byte > shard_sizes[rel]:
            raise ValueError(
                f"window_uid={row['window_uid']} exceeds shard {rel} size "
                f"({end_byte} > {shard_sizes[rel]})"
            )

    return meta


class ShardedEEGDataset(Dataset):
    """Zero-copy memmap Dataset over Layer 2 sharded EEG windows.

    Outputs the exact sample dictionary contract of
    :class:`neobert.eeg.data.EEGWindowDataset`:
    ``{"patches": (T, C, P), "coords": (T, C, 4), "valid": (T, C),
    "subject_id": int, "dataset_id": int}``.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "train",
        patch_samples: int = 32,
        patch_stride: int = 32,
        normalization: str = "robust",
        clamp: Optional[float] = 10.0,
        asinh: bool = False,
        augment: Optional[EEGAugment] = None,
        verify: bool = True,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if patch_samples < 1 or patch_stride < 1:
            raise ValueError("patch_samples and patch_stride must be positive")
        if normalization not in ("robust", "window_zscore", "none"):
            raise ValueError(
                "normalization must be 'robust', 'window_zscore', or 'none'"
            )
        if clamp is not None and clamp <= 0:
            raise ValueError("clamp must be positive")

        self.root_dir = Path(root_dir)
        self.split = split
        self.patch_samples = int(patch_samples)
        self.patch_stride = int(patch_stride)
        self.normalization = normalization
        self.clamp = None if clamp is None else float(clamp)
        self.asinh = bool(asinh)
        self.augment = augment

        if verify:
            self.meta = verify_shard_corpus(self.root_dir)
        else:
            self.meta = json.loads(
                (self.root_dir / "build_meta.json").read_text(encoding="utf-8")
            )

        fmt = self.meta["manifest_format"]
        self.sfreq = float(self.meta["target_sfreq"])
        self.window_samples = int(self.meta["window_samples"])
        if self.window_samples < self.patch_samples:
            raise ValueError("window_samples is shorter than patch_samples")

        split_id = SPLIT_TO_ID[split]
        all_rows = _read_table(self.root_dir / self.meta["manifest_file"], fmt)
        self.rows = [row for row in all_rows if int(row["split"]) == split_id]

        rec_rows = _read_table(self.root_dir / self.meta["recordings_file"], fmt)
        self._recordings: Dict[int, Dict[str, Any]] = {}
        for rec in rec_rows:
            rec_id = int(rec["recording_id"])
            n_ch = int(rec["n_channels"])
            xyz = np.asarray(
                json.loads(rec["coords_flat_json"]), dtype=np.float32
            ).reshape(n_ch, 3)
            coords4 = np.zeros((n_ch, 4), dtype=np.float32)
            coords4[:, :3] = xyz
            self._recordings[rec_id] = {
                "coords": torch.from_numpy(coords4),
                "median": np.asarray(
                    json.loads(rec["channel_median_json"]), dtype=np.float32
                )[:, None],
                "iqr": np.asarray(
                    json.loads(rec["channel_iqr_json"]), dtype=np.float32
                )[:, None],
                "scale_uv_per_lsb": float(rec["scale_uv_per_lsb"]),
                "reference_type": ID_TO_REFERENCE[int(rec["reference_type"])],
                # Corpora written before device tracking default to scalp EEG.
                "device": ID_TO_DEVICE.get(int(rec.get("device", 0)), "eeg"),
            }

        # Precompute centered patch timestamps for this window geometry.
        num_tokens = (self.window_samples - self.patch_samples) // self.patch_stride + 1
        self._patch_centres = (
            torch.arange(num_tokens, dtype=torch.float32) * self.patch_stride
            + self.patch_samples / 2.0
            - self.window_samples / 2.0
        ) / self.sfreq

        # Lazily populated per worker process for fork/spawn safety.
        self._memmaps: Dict[str, np.memmap] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _get_memmap(self, relpath: str) -> np.memmap:
        mm = self._memmaps.get(relpath)
        if mm is None:
            path = self.root_dir / relpath
            mm = np.memmap(path, dtype=np.int16, mode="r")
            self._memmaps[relpath] = mm
        return mm

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_memmaps"] = {}
        return state

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if index < 0:
            index += len(self.rows)
        if index < 0 or index >= len(self.rows):
            raise IndexError(index)

        row = self.rows[index]
        rec = self._recordings[int(row["recording_id"])]
        n_ch = int(row["n_channels"])
        win_len = int(row["window_samples"])
        elem_offset = int(row["byte_offset"]) // 2

        mm = self._get_memmap(row["shard_relpath"])
        raw_i16 = mm[elem_offset : elem_offset + n_ch * win_len].reshape(n_ch, win_len)
        seg = raw_i16.astype(np.float32) * rec["scale_uv_per_lsb"]

        if self.normalization == "robust":
            seg = (seg - rec["median"]) / rec["iqr"]
        elif self.normalization == "window_zscore":
            mean = seg.mean(axis=-1, keepdims=True)
            std = np.maximum(seg.std(axis=-1, keepdims=True), 1e-6)
            seg = (seg - mean) / std

        if self.clamp is not None:
            seg = np.clip(seg, -self.clamp, self.clamp)
        if self.asinh:
            seg = np.arcsinh(seg)

        ch_valid = unpack_valid_mask(bytes.fromhex(row["valid_mask_hex"]), n_ch)
        if not ch_valid.all():
            seg = np.where(ch_valid[:, None], seg, 0.0)

        seg_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
        patches = (
            seg_t.unfold(dimension=-1, size=self.patch_samples, step=self.patch_stride)
            .transpose(0, 1)
            .contiguous()
        )
        num_tokens = patches.shape[0]

        coords = rec["coords"][None, :, :].expand(num_tokens, n_ch, 4).clone()
        coords[..., 3] = self._patch_centres[:, None]
        valid = (
            torch.from_numpy(ch_valid)[None, :]
            .expand(num_tokens, n_ch)
            .clone()
        )

        sample: Dict[str, Any] = {
            "patches": patches,
            "coords": coords,
            "valid": valid,
            "subject_id": int(row["subject_index"]),
            "dataset_id": int(row["dataset_index"]),
        }
        if self.augment is not None:
            sample = self.augment(sample)
        return sample


def _temperature_targets(
    counts: np.ndarray, alpha: float, total: int, floor_one: bool
) -> np.ndarray:
    """Split ``total`` draws across ``counts`` with weights ``count_i ** alpha``.

    ``floor_one`` guarantees every group keeps at least one window, which is
    what the dataset level wants (a handful of groups, each a real corpus).  The
    subject level must not use it: with tens of thousands of subjects the floor
    would inflate the pool far beyond ``total``.
    """
    weights = np.power(counts, float(alpha))
    probs = weights / weights.sum()
    targets = np.rint(probs * total).astype(np.int64)
    if floor_one:
        targets = np.maximum(1, targets)
    return targets


def _draw_from_chunks(
    rng: np.random.Generator, chunks: Sequence[np.ndarray], targets: np.ndarray
) -> np.ndarray:
    """Draw ``targets[i]`` indices from ``chunks[i]``, repeating when short."""
    parts: List[np.ndarray] = []
    for chunk, target in zip(chunks, targets):
        target = int(target)
        if target <= 0:
            continue
        if target <= chunk.shape[0]:
            parts.append(rng.choice(chunk, size=target, replace=False))
            continue
        full_reps, rem = divmod(target, chunk.shape[0])
        parts.extend([chunk] * full_reps)
        if rem > 0:
            parts.append(rng.choice(chunk, size=rem, replace=False))
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts, axis=0)


class DistributedChannelBucketSampler(Sampler[List[int]]):
    """Synchronized channel-bucket BatchSampler for single-node 1-8 GPU DeepSpeed.

    Guarantees that at every global step all ranks consume the **same** channel
    bucket ``B0..B3`` with disjoint micro-batches, preventing cross-rank
    AllReduce stragglers and minimizing padding overhead. Also applies:

    - Per-subject window cap per epoch (``max_windows_per_subject``).
    - Temperature-scaled dataset balancing (``p_d ∝ N_d^dataset_alpha``).
    - Temperature-scaled **subject** balancing inside each dataset
      (``p_s ∝ N_s^subject_alpha``).  This is the level that matters: a single
      corpus such as TUEG contributes tens of thousands of subjects, so
      dataset-level weighting alone cannot stop one long ICU recording from
      outnumbering a whole cognitive cohort.  ``subject_alpha = 1.0`` keeps the
      legacy behaviour (subjects contribute in proportion to their windows).
    - Exact deterministic mid-epoch resume via ``set_epoch`` + ``set_step_offset``.
    """

    is_distributed_bucket_sampler: bool = True

    def __init__(
        self,
        dataset: ShardedEEGDataset,
        bucket_batch_sizes: Union[int, Mapping[int, int]] = 8,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 0,
        max_windows_per_subject: Optional[int] = 1440,
        dataset_alpha: float = 0.6,
        subject_alpha: float = 1.0,
        drop_last: bool = True,
        allowed_buckets: Optional[Sequence[int]] = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"invalid rank={rank} for world_size={world_size}")
        if max_windows_per_subject is not None and max_windows_per_subject < 1:
            raise ValueError("max_windows_per_subject must be >= 1 or None")
        if dataset_alpha < 0.0:
            raise ValueError("dataset_alpha must be >= 0")
        if subject_alpha < 0.0:
            raise ValueError("subject_alpha must be >= 0")

        self.dataset = dataset
        if isinstance(bucket_batch_sizes, int):
            if bucket_batch_sizes < 1:
                raise ValueError("bucket_batch_sizes must be >= 1")
            self.bucket_batch_sizes = {b: int(bucket_batch_sizes) for b in range(4)}
        else:
            normalized_bs = {int(k): int(v) for k, v in bucket_batch_sizes.items()}
            self.bucket_batch_sizes = {
                b: int(normalized_bs.get(b, 8)) for b in range(4)
            }
            if any(v < 1 for v in self.bucket_batch_sizes.values()):
                raise ValueError("all bucket batch sizes must be >= 1")
        self.batch_size = self.bucket_batch_sizes[0]

        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.max_windows_per_subject = (
            None if max_windows_per_subject is None else int(max_windows_per_subject)
        )
        self.dataset_alpha = float(dataset_alpha)
        self.subject_alpha = float(subject_alpha)
        self.drop_last = bool(drop_last)
        self.allowed_buckets = (
            None if allowed_buckets is None else frozenset(int(b) for b in allowed_buckets)
        )

        # Pre-index rows by (bucket, dataset_id, canonical_subject_id).
        self._by_subject: Dict[Tuple[int, str, str], np.ndarray] = {}
        grouped: Dict[Tuple[int, str, str], List[int]] = defaultdict(list)
        for idx, row in enumerate(dataset.rows):
            bucket = int(row["channel_bucket"])
            if self.allowed_buckets is not None and bucket not in self.allowed_buckets:
                continue
            key = (
                bucket,
                str(row["dataset_id"]),
                str(row["canonical_subject_id"]),
            )
            grouped[key].append(idx)
        for key in sorted(grouped):
            self._by_subject[key] = np.asarray(grouped[key], dtype=np.int64)

        self.epoch = 0
        self.step_offset = 0
        self._cached_epoch: Optional[int] = None
        self._cached_batches: List[List[int]] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_step_offset(self, step_offset: int) -> None:
        if step_offset < 0:
            raise ValueError("step_offset must be >= 0")
        self.step_offset = int(step_offset)

    def _build_epoch_batches(self, epoch: int) -> List[List[int]]:
        if self._cached_epoch == epoch:
            return self._cached_batches

        rng = np.random.default_rng(self.seed + epoch * 1_000_003)

        # 1. Per-subject cap, then temperature-scaled subject balancing inside
        #    each (bucket, dataset).  The pool size of a dataset is preserved, so
        #    the dataset-level weights below still reflect real corpus volume.
        bucket_ds_indices: Dict[int, Dict[str, np.ndarray]] = defaultdict(dict)
        capped: Dict[Tuple[int, str], Tuple[List[np.ndarray], List[int]]] = {}
        for (bucket, ds_id, _subj), idxs in self._by_subject.items():
            if (
                self.max_windows_per_subject is not None
                and idxs.shape[0] > self.max_windows_per_subject
            ):
                chosen = rng.choice(
                    idxs, size=self.max_windows_per_subject, replace=False
                )
            else:
                chosen = idxs.copy()
            chunks, counts = capped.setdefault((bucket, ds_id), ([], []))
            chunks.append(chosen)
            counts.append(int(chosen.shape[0]))

        for (bucket, ds_id), (chunks, counts) in sorted(capped.items()):
            subject_counts = np.asarray(counts, dtype=np.float64)
            total = int(subject_counts.sum())
            if total == 0:
                continue
            if len(chunks) == 1 or math.isclose(self.subject_alpha, 1.0):
                pool_ds = np.concatenate(chunks, axis=0)
            else:
                targets = _temperature_targets(
                    subject_counts, self.subject_alpha, total, floor_one=False
                )
                pool_ds = _draw_from_chunks(rng, chunks, targets)
            bucket_ds_indices[bucket][ds_id] = pool_ds

        # 2. Temperature-scaled dataset resampling within each bucket.
        global_batches: List[Tuple[int, np.ndarray]] = []
        for bucket in sorted(bucket_ds_indices):
            ds_map = bucket_ds_indices[bucket]
            ds_names = sorted(ds_map)
            raw_counts = np.asarray(
                [ds_map[d].shape[0] for d in ds_names], dtype=np.float64
            )
            total_bucket = int(raw_counts.sum())
            if total_bucket == 0:
                continue

            if len(ds_names) == 1 or math.isclose(self.dataset_alpha, 1.0):
                pool = np.concatenate([ds_map[d] for d in ds_names], axis=0)
            else:
                targets = _temperature_targets(
                    raw_counts, self.dataset_alpha, total_bucket, floor_one=True
                )
                pool = _draw_from_chunks(
                    rng, [ds_map[d] for d in ds_names], targets
                )

            rng.shuffle(pool)
            bs = self.bucket_batch_sizes[bucket]
            global_bs = bs * self.world_size
            n_full = pool.shape[0] // global_bs
            for i in range(n_full):
                chunk = pool[i * global_bs : (i + 1) * global_bs]
                global_batches.append((bucket, chunk))
            if not self.drop_last and pool.shape[0] % global_bs >= self.world_size:
                rem = pool[n_full * global_bs :]
                per_rank = rem.shape[0] // self.world_size
                if per_rank > 0:
                    global_batches.append(
                        (bucket, rem[: per_rank * self.world_size])
                    )

        # 3. Synchronized global batch shuffle across buckets (same order on all ranks).
        order = rng.permutation(len(global_batches))
        rank_batches: List[List[int]] = []
        for idx in order:
            _bucket, chunk = global_batches[int(idx)]
            per_rank = chunk.shape[0] // self.world_size
            start = self.rank * per_rank
            rank_batches.append(chunk[start : start + per_rank].tolist())

        self._cached_epoch = epoch
        self._cached_batches = rank_batches
        return rank_batches

    def __len__(self) -> int:
        batches = self._build_epoch_batches(self.epoch)
        return max(0, len(batches) - self.step_offset)

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._build_epoch_batches(self.epoch)
        start = min(self.step_offset, len(batches))
        for batch in batches[start:]:
            yield batch


def build_sharded_dataloader(
    root_dir: Union[str, Path],
    split: str = "train",
    bucket_batch_sizes: Union[int, Mapping[int, int]] = 8,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
    max_windows_per_subject: Optional[int] = 1440,
    dataset_alpha: float = 0.6,
    subject_alpha: float = 1.0,
    drop_last: bool = True,
    allowed_buckets: Optional[Sequence[int]] = None,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    augment: Optional[EEGAugment] = None,
    **dataset_kwargs,
) -> DataLoader:
    """Build a DataLoader backed by Layer 2 shards and synchronized bucket sampling."""
    dataset = ShardedEEGDataset(
        root_dir=root_dir,
        split=split,
        augment=augment,
        **dataset_kwargs,
    )
    sampler = DistributedChannelBucketSampler(
        dataset=dataset,
        bucket_batch_sizes=bucket_batch_sizes,
        world_size=world_size,
        rank=rank,
        seed=seed,
        max_windows_per_subject=max_windows_per_subject,
        dataset_alpha=dataset_alpha,
        subject_alpha=subject_alpha,
        drop_last=drop_last,
        allowed_buckets=allowed_buckets,
    )
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    loader_kwargs: Dict[str, Any] = {
        "batch_sampler": sampler,
        "collate_fn": EEGCollator(),
        "num_workers": int(num_workers),
        "persistent_workers": num_workers > 0,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)
