#!/usr/bin/env python3
"""Auto-fetch PhysioNet EEGMMIDB via MNE, build 15 s shards, run Tiny JEPA
ablations (A0 Random Init, A1 VICReg, A2 TC-SIGReg, A3 + Denoising-JEPA,
optional A4 + DiCT, A5/A6 + Hybrid Stem), and evaluate on strictly held-out
subjects with both uniform mean-pool and hemisphere-lateralized spatial-aware
frozen linear probes.

Example (fast 30-subject run, ~450 MB download, 2000 steps per arm):
    .venv/bin/python scripts/run_eegmmidb_ablation.py \
        --config conf/eeg_tiny_ablation.yaml \
        --num-subjects 30 \
        --max-steps 2000

Full 105-clean-subject v2 run (stem & denoising ablation):
    .venv/bin/python scripts/run_eegmmidb_ablation.py \
        --config conf/eeg_tiny_ablation.yaml \
        --num-subjects 105 \
        --max-steps 5000 \
        --arms A0_random_init A2_tc_sigreg A3_tc_sigreg_denoising \
               A5_tc_sigreg_hybrid_stem A6_tc_sigreg_denoising_hybrid_stem
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from neobert.eeg.benchmark import (
    count_parameter_budget,
    make_random_init_reference,
    normalized_balanced_accuracy,
)
from neobert.eeg.data import (
    EEGRecord,
    canonicalize_coords,
    coords_from_names,
    preprocess_record,
)
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from neobert.eeg.pipeline import run_pretraining
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter, verify_shard_corpus

# Known EEGMMIDB subjects with 128 Hz or malformed annotation runs.
KNOWN_PROBLEMATIC_SUBJECTS = {88, 89, 92, 100}

# Runs 4, 8, 12 are Motor Imagery: T1 = left fist, T2 = right fist.
MI_LR_RUNS = (4, 8, 12)
ALL_RUNS = tuple(range(1, 15))

def layer_pattern(kind: str, num_layers: int) -> Tuple[str, ...]:
    """Attention layout presets, scaled to the backbone depth.

    ``f3`` keeps the reference ``[t, s, t, f]`` cycle, ``f1`` keeps a single
    full-cross-axis layer in the last block, ``f0`` removes full attention
    entirely (both axes factorised).  Ties the ablation to ``num_hidden_layers``
    so the same arm definition works on Tiny and Anchor configs.
    """
    if num_layers < 2:
        raise ValueError("layer pattern needs at least 2 layers")
    if kind == "f3":
        return tuple("t s t f".split()[i % 4] for i in range(num_layers))
    if kind == "f1":
        head = tuple("t s".split()[i % 2] for i in range(num_layers - 2))
        return head + ("t", "f")
    if kind == "f0":
        return tuple("t s".split()[i % 2] for i in range(num_layers))
    raise ValueError(f"unknown layer pattern {kind!r}")


ABLATION_ARMS: Dict[str, Dict[str, Any]] = {
    "A0_random_init": {
        "train": False,
        "objective": {},
    },
    # B0: step-0 control for the F0 layout (no full attention).
    "A0_random_init_hybrid_f0": {
        "train": False,
        "model": {
            "stem_type": "hybrid",
        },
        "layer_pattern": "f0",
        "objective": {},
    },
    "A0_random_init_hybrid_stem": {
        "train": False,
        "model": {
            "stem_type": "hybrid",
        },
        "objective": {},
    },
    "A1_vicreg": {
        "train": True,
        "objective": {
            "vicreg_weight": 0.05,
            "sigreg_weight": 0.0,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A2_tc_sigreg": {
        "train": True,
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A3_tc_sigreg_denoising": {
        "train": True,
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.15,
            "online_offset_sd": 0.10,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A4_tc_sigreg_denoising_dict": {
        "train": True,
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.15,
            "online_offset_sd": 0.10,
            "use_dict": True,
            "dict_weight": 0.05,
        },
    },
    "A5_tc_sigreg_hybrid_stem": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A6_tc_sigreg_denoising_hybrid_stem": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.15,
            "online_offset_sd": 0.10,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    # Hard masking: every mask is a full-channel 1.5-2.5 s block, so a masked
    # token has no visible neighbour at the same time index (kills the local
    # spatial-interpolation shortcut that volume conduction otherwise permits).
    "A7_tc_sigreg_hybrid_hard_mask": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    # Hard-mask sweeps: longer blocks, denser coverage, and a mixed recipe that
    # keeps a fifth of the masks spatial with a radius wider than volume
    # conduction, so multi-montage pretraining does not reopen the shortcut.
    "A9_tc_sigreg_hybrid_hard_mask_long": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "masking": {
            "span_choices": [6, 8, 10],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A10_tc_sigreg_hybrid_hard_mask_dense": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "schedule": {
            "start_ratio": 0.7,
            "end_ratio": 0.7,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A11_tc_sigreg_hybrid_hard_mask_mixed": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 0.8,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.2,
            "spatial_radius": 0.09,
            "channel_consistent": False,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    # Attention-layout ablation on the locked recipe: one full-cross-axis layer
    # (F1) versus none (F0), both keeping the hybrid stem and hard masking.
    "A12_tc_sigreg_hybrid_hard_mask_f1": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "layer_pattern": "f1",
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A13_tc_sigreg_hybrid_hard_mask_f0": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "layer_pattern": "f0",
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    # LUNA latent-compression sweep on the F0 layout (B3-B5).
    "A14_luna_f0_q8": {
        "train": True,
        "model": {
            "model_type": "luna",
            "stem_type": "hybrid",
            "num_queries": 8,
        },
        "layer_pattern": "f0",
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A15_luna_f0_q16": {
        "train": True,
        "model": {
            "model_type": "luna",
            "stem_type": "hybrid",
            "num_queries": 16,
        },
        "layer_pattern": "f0",
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    "A16_luna_f0_q32": {
        "train": True,
        "model": {
            "model_type": "luna",
            "stem_type": "hybrid",
            "num_queries": 32,
        },
        "layer_pattern": "f0",
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
        },
    },
    # Latent JEPA + log-magnitude spectral anchor on the reconstruct support.
    "A8_tc_sigreg_hybrid_fft": {
        "train": True,
        "model": {
            "stem_type": "hybrid",
        },
        "objective": {
            "vicreg_weight": 0.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
            "online_noise_sd": 0.0,
            "online_offset_sd": 0.0,
            "use_dict": False,
            "dict_weight": 0.0,
            "use_fft": True,
            "fft_weight": 0.1,
        },
    },
}


def _select_subjects(num_subjects: int, seed: int) -> Tuple[List[int], List[int], List[int]]:
    """Deterministically split EEGMMIDB subjects into pretrain-train / pretrain-val / probe."""
    pool = [s for s in range(1, 110) if s not in KNOWN_PROBLEMATIC_SUBJECTS]
    if num_subjects > len(pool):
        num_subjects = len(pool)
    selected = pool[:num_subjects]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(selected).tolist()

    n_probe = max(5, int(round(len(perm) * 0.2)))
    if len(perm) - n_probe < 4:
        n_probe = max(2, len(perm) // 3)
    probe_subjects = sorted(perm[:n_probe])
    pretrain_pool = perm[n_probe:]

    n_val = max(1, int(round(len(pretrain_pool) * 0.1)))
    val_subjects = sorted(pretrain_pool[:n_val])
    train_subjects = sorted(pretrain_pool[n_val:])
    return train_subjects, val_subjects, probe_subjects


def _load_eegbci_files(subject: int, runs: Sequence[int], raw_dir: Path) -> List[str]:
    import mne

    raw_dir.mkdir(parents=True, exist_ok=True)
    return list(
        mne.datasets.eegbci.load_data(
            subject, list(runs), path=str(raw_dir), update_path=False, verbose=False
        )
    )


def _download_subjects_parallel(
    subjects: Sequence[int],
    runs: Sequence[int],
    raw_dir: Path,
    workers: int = 8,
) -> Dict[int, List[str]]:
    """Download all (subject, run) EDFs concurrently.

    PhysioNet throttles per-connection throughput (~35 s/subject serially);
    per-subject parallelism cuts the 105-subject fetch from ~1 h to minutes.
    Failures are collected per subject instead of aborting the batch.
    """
    from concurrent.futures import ThreadPoolExecutor

    subjects = sorted(set(int(s) for s in subjects))
    fetched: Dict[int, List[str]] = {}
    failures: Dict[int, str] = {}

    def _one(subj: int):
        try:
            return subj, _load_eegbci_files(subj, runs, raw_dir), None
        except Exception as exc:  # noqa: BLE001 - per-subject isolation
            return subj, None, str(exc)

    t0 = time.time()
    print(f"[download] Fetching {len(subjects)} subjects x {len(runs)} runs with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for subj, files, err in pool.map(_one, subjects):
            if err is None:
                fetched[subj] = files
            else:
                failures[subj] = err
                print(f"  [warn] subject {subj:03d} download failed: {err}")
    print(
        f"[download] {len(fetched)}/{len(subjects)} subjects ready in {(time.time() - t0) / 60.0:.1f} min"
    )
    return fetched



def _read_and_standardize_raw(edf_path: str):
    import mne

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    mne.datasets.eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore")
    raw.pick("eeg")
    return raw


def _extract_coords_from_raw(raw) -> np.ndarray:
    names = list(raw.ch_names)
    montage = raw.get_montage()
    positions = montage.get_positions()["ch_pos"] if montage is not None else {}
    if all(name in positions and np.all(np.isfinite(positions[name])) for name in names):
        xyz = np.asarray([positions[name] for name in names], dtype=np.float32)
        return canonicalize_coords(torch.from_numpy(xyz)).numpy()[:, :3]
    return coords_from_names(names, strict=False).numpy()[:, :3]


def _epoch_tokens(
    signal_uv: np.ndarray,
    sfreq: float,
    coords_xyz: np.ndarray,
    ch_names: Sequence[str],
    subject: int,
    epoch_samples: int,
    patch_len: int,
    centres: torch.Tensor,
    target_sfreq: float = 256.0,
    channel_subset: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Preprocess one raw epoch (channels, samples) into (T, C, patch) tokens.

    ``channel_subset`` selects channels *before* re-referencing, so a 19-channel
    evaluation gets a 19-channel average reference instead of inheriting the
    64-channel common mean.
    """
    coords_t = torch.as_tensor(coords_xyz).float()
    if channel_subset is not None:
        lookup = {str(name).upper(): idx for idx, name in enumerate(ch_names)}
        try:
            indices = [lookup[str(name).upper()] for name in channel_subset]
        except KeyError as exc:
            raise ValueError(f"channel {exc} missing from montage") from None
        signal_uv = np.asarray(signal_uv)[indices]
        coords_t = coords_t[indices]
        ch_names = [ch_names[i] for i in indices]
    rec = EEGRecord(
        signal=torch.from_numpy(np.ascontiguousarray(signal_uv)).float(),
        channel_names=list(ch_names),
        sfreq=sfreq,
        coords=coords_t,
        subject_id=subject,
        dataset_id=0,
    )
    rec = preprocess_record(
        rec,
        target_sfreq=target_sfreq,
        bandpass=(0.5, 45.0),
        notch=(50.0, 60.0),
        reference="average",
        normalization="robust",
        clamp=10.0,
        asinh=False,
    )
    sig = rec.signal
    if sig.shape[-1] < epoch_samples:
        sig = F.pad(sig, (0, epoch_samples - sig.shape[-1]))
    else:
        sig = sig[:, :epoch_samples]
    # (C, T_patches, patch_len) -> (T_patches, C, patch_len)
    patches = sig.unfold(-1, patch_len, patch_len).transpose(0, 1).contiguous()
    channels = patches.shape[1]
    coords = rec.coords[None, :, :].expand(centres.numel(), channels, 4).clone()
    coords[..., 3] = centres[:, None]
    return patches, coords


CORPUS_PREPROCESS = {
    "bandpass": [0.5, 45.0],
    "notch": [50.0, 60.0],
    "reference": "average",
    "normalization": "robust",
    "clamp": 10.0,
    "max_abs_uv": 500.0,
    "min_std_uv": 0.1,
    "min_valid_channel_frac": 0.50,
}


def corpus_fingerprint(
    *,
    train_subjects: Sequence[int],
    val_subjects: Sequence[int],
    runs: Sequence[int],
    window_seconds: float,
    target_sfreq: float,
) -> str:
    """Identity of the data a corpus was built from.

    A stale corpus that silently serves a different subject split leaks probe
    subjects into pretraining, so reuse is gated on this digest.
    """
    import hashlib

    payload = {
        "train": sorted(int(value) for value in train_subjects),
        "val": sorted(int(value) for value in val_subjects),
        "runs": sorted(int(value) for value in runs),
        "window_seconds": float(window_seconds),
        "target_sfreq": float(target_sfreq),
        "preprocess": CORPUS_PREPROCESS,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def build_eegmmidb_corpus(
    *,
    corpus_dir: Path,
    raw_dir: Path,
    train_subjects: Sequence[int],
    val_subjects: Sequence[int],
    runs: Sequence[int],
    window_seconds: float = 15.0,
    target_sfreq: float = 256.0,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Download EEGMMIDB runs for pretrain subjects and write Layer-2 shards."""
    meta_path = corpus_dir / "build_meta.json"
    expected_fingerprint = corpus_fingerprint(
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        runs=runs,
        window_seconds=window_seconds,
        target_sfreq=target_sfreq,
    )
    if meta_path.is_file() and not rebuild:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stored = meta.get("corpus_fingerprint")
        if stored is None:
            raise RuntimeError(
                f"{corpus_dir} predates corpus fingerprints; rebuild it with "
                "--rebuild-corpus so the subject split can be verified"
            )
        if stored != expected_fingerprint:
            raise RuntimeError(
                f"corpus fingerprint mismatch at {corpus_dir}: "
                f"stored={stored} expected={expected_fingerprint}. "
                "The existing shards were built from a different subject split, "
                "runs or preprocessing; pass --rebuild-corpus."
            )
        print(f"[corpus] Reusing verified shard corpus at {corpus_dir}")
        verify_shard_corpus(corpus_dir)
        return meta

    print(
        f"[corpus] Building {window_seconds:.1f}s shards at {corpus_dir} "
        f"(train={len(train_subjects)} subj, val={len(val_subjects)} subj, runs={list(runs)})"
    )
    preprocess_cfg = PreprocessConfig(
        target_sfreq=target_sfreq,
        bandpass=(0.5, 45.0),
        highpass_before_resample=0.5,
        notch_freqs=(50.0, 60.0),
        window_seconds=window_seconds,
        window_stride_seconds=window_seconds,
        max_abs_uv=500.0,
        min_std_uv=0.1,
        max_constant_frac=0.20,
        min_valid_channel_frac=0.50,
        min_valid_channels=8,
        allow_sparse=False,
    )
    writer = ShardWriter(
        root_dir=corpus_dir,
        config=preprocess_cfg,
        manifest_format="parquet",
    )

    split_map = {s: "train" for s in train_subjects}
    split_map.update({s: "val" for s in val_subjects})

    total_windows = 0
    downloaded = _download_subjects_parallel(sorted(split_map), runs, raw_dir)
    for subj in sorted(split_map):
        split = split_map[subj]
        files = downloaded.get(subj)
        if not files:
            continue
        for run_idx, edf_path in zip(runs, files):
            try:
                raw = _read_and_standardize_raw(edf_path)
                sfreq = float(raw.info["sfreq"])
                if sfreq < 159.0:
                    continue
                # MNE stores Volts; ShardWriter expects microvolts.
                signal_uv = (raw.get_data() * 1e6).astype(np.float32, copy=False)
                coords_xyz = _extract_coords_from_raw(raw)
                written = writer.add_record(
                    signal=signal_uv,
                    channel_names=list(raw.ch_names),
                    sfreq=sfreq,
                    dataset_id="eegmmidb",
                    subject_id=f"S{subj:03d}",
                    session_id=f"R{run_idx:02d}",
                    split=split,
                    reference_type="unknown",
                    coords=coords_xyz,
                )
                total_windows += int(written)
            except Exception as exc:
                print(f"  [warn] S{subj:03d} R{run_idx:02d} skipped: {exc}")

    meta = writer.finalize()
    meta["corpus_fingerprint"] = expected_fingerprint
    meta["split_subjects"] = {
        "train": sorted(int(value) for value in train_subjects),
        "val": sorted(int(value) for value in val_subjects),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    verify_shard_corpus(corpus_dir)
    print(f"[corpus] Finalized {total_windows} windows ({meta.get('counts', {})})")
    return meta


def load_probe_dataset(
    *,
    probe_subjects: Sequence[int],
    raw_dir: Path,
    runs: Sequence[int] = MI_LR_RUNS,
    epoch_seconds: float = 4.0,
    target_sfreq: float = 256.0,
    patch_len: int = 128,
    channel_subset: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Load held-out subject Left/Right fist Motor Imagery epochs for frozen probe."""
    import mne

    all_patches: List[torch.Tensor] = []
    all_coords: List[torch.Tensor] = []
    all_labels: List[int] = []
    all_subjects: List[int] = []

    epoch_samples = int(round(epoch_seconds * target_sfreq))
    num_patches = epoch_samples // patch_len
    centres = (
        torch.arange(num_patches, dtype=torch.float32) * patch_len
        + patch_len / 2.0
        - epoch_samples / 2.0
    ) / target_sfreq

    downloaded = _download_subjects_parallel(probe_subjects, runs, raw_dir)
    for subj in probe_subjects:
        files = downloaded.get(int(subj))
        if not files:
            continue

        for edf_path in files:
            try:
                raw = _read_and_standardize_raw(edf_path)
                sfreq = float(raw.info["sfreq"])
                if sfreq < 159.0:
                    continue
                events, event_id = mne.events_from_annotations(
                    raw, event_id={"T1": 0, "T2": 1}, verbose=False
                )
                if len(events) == 0:
                    continue
                epochs = mne.Epochs(
                    raw,
                    events,
                    event_id=event_id,
                    tmin=0.0,
                    tmax=epoch_seconds,
                    baseline=None,
                    preload=True,
                    verbose=False,
                )
                data_uv = epochs.get_data() * 1e6  # (N, C, T_raw)
                labels = epochs.events[:, -1]
                coords_xyz = torch.from_numpy(_extract_coords_from_raw(raw))
                ch_names = list(raw.ch_names)

                for trial_idx in range(data_uv.shape[0]):
                    patches, coords = _epoch_tokens(
                        data_uv[trial_idx],
                        sfreq,
                        coords_xyz,
                        ch_names,
                        int(subj),
                        epoch_samples,
                        patch_len,
                        centres,
                        target_sfreq=target_sfreq,
                        channel_subset=channel_subset,
                    )
                    all_patches.append(patches)
                    all_coords.append(coords)
                    all_labels.append(int(labels[trial_idx]))
                    all_subjects.append(int(subj))
            except Exception as exc:
                print(f"  [warn] probe S{subj:03d} file skipped: {exc}")

    if not all_patches:
        raise RuntimeError("No probe epochs were loaded from EEGMMIDB")

    patches_t = torch.stack(all_patches, dim=0)
    coords_t = torch.stack(all_coords, dim=0)
    valid_t = torch.ones(patches_t.shape[:3], dtype=torch.bool)
    return (
        patches_t,
        coords_t,
        valid_t,
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_subjects, dtype=np.int64),
    )


def load_rest_probe_dataset(
    *,
    probe_subjects: Sequence[int],
    raw_dir: Path,
    runs: Sequence[int] = (1, 2),
    epoch_seconds: float = 4.0,
    target_sfreq: float = 256.0,
    patch_len: int = 128,
    max_epochs_per_run: int = 30,
    channel_subset: Optional[Sequence[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Eyes-open (run 1) vs eyes-closed (run 2) epochs: label 0=open, 1=closed.

    Occipital alpha is strongly modulated by eye state, so this readout has a
    much higher cross-subject SNR than motor imagery.  It separates "the
    objective learns nothing" from "MI is simply hard".
    """
    labels_by_run = {1: 0, 2: 1}

    all_patches: List[torch.Tensor] = []
    all_coords: List[torch.Tensor] = []
    all_labels: List[int] = []
    all_subjects: List[int] = []

    epoch_samples = int(round(epoch_seconds * target_sfreq))
    num_patches = epoch_samples // patch_len
    centres = (
        torch.arange(num_patches, dtype=torch.float32) * patch_len
        + patch_len / 2.0
        - epoch_samples / 2.0
    ) / target_sfreq

    downloaded = _download_subjects_parallel(probe_subjects, runs, raw_dir)
    for subj in probe_subjects:
        files = downloaded.get(int(subj))
        if not files:
            continue
        for run_idx, edf_path in zip(runs, files):
            try:
                raw = _read_and_standardize_raw(edf_path)
                sfreq = float(raw.info["sfreq"])
                if sfreq < 159.0:
                    continue
                data_uv = (raw.get_data() * 1e6).astype(np.float32, copy=False)
                # Slice on the native sample grid; preprocessing resamples to
                # target_sfreq and truncates to epoch_samples there.
                epoch_samples_raw = int(round(epoch_seconds * sfreq))
                n_epochs = min(
                    max_epochs_per_run, data_uv.shape[-1] // epoch_samples_raw
                )
                coords_xyz = _extract_coords_from_raw(raw)
                ch_names = list(raw.ch_names)
                for epoch_idx in range(n_epochs):
                    start = epoch_idx * epoch_samples_raw
                    patches, coords = _epoch_tokens(
                        data_uv[:, start : start + epoch_samples_raw],
                        sfreq,
                        coords_xyz,
                        ch_names,
                        int(subj),
                        epoch_samples,
                        patch_len,
                        centres,
                        target_sfreq=target_sfreq,
                        channel_subset=channel_subset,
                    )
                    all_patches.append(patches)
                    all_coords.append(coords)
                    all_labels.append(labels_by_run[int(run_idx)])
                    all_subjects.append(int(subj))
            except Exception as exc:
                print(f"  [warn] rest probe S{subj:03d} R{run_idx:02d} skipped: {exc}")

    if not all_patches:
        raise RuntimeError("No eyes-open/closed epochs were loaded from EEGMMIDB")

    patches_t = torch.stack(all_patches, dim=0)
    coords_t = torch.stack(all_coords, dim=0)
    valid_t = torch.ones(patches_t.shape[:3], dtype=torch.bool)
    return (
        patches_t,
        coords_t,
        valid_t,
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_subjects, dtype=np.int64),
    )


READOUT_SPECS: Dict[str, Tuple[int, ...]] = {
    "last": (-1,),
    "mid": (),  # resolved to the middle layer at runtime
    "last2": (-2, -1),  # concatenation of the last two layers
}


def _resolve_readout_layers(num_states: int, spec: Sequence[int]) -> Tuple[int, ...]:
    if not spec:
        return (max(0, num_states // 2 - 1),)
    return tuple(idx if idx >= 0 else num_states + idx for idx in spec)


@torch.no_grad()
def _pool_representation(
    hidden: torch.Tensor,
    valid: torch.Tensor,
    coords: torch.Tensor,
    midline_threshold_m: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray]:
    bsz = hidden.shape[0]
    v_flat = valid.reshape(bsz, -1)
    vf = v_flat.unsqueeze(-1).float()
    pooled_mean = (hidden * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)

    x = coords[..., 0].reshape(bsz, -1)  # RAS x in metres: <0 left, >0 right
    left_m = (v_flat & (x < -midline_threshold_m)).unsqueeze(-1).float()
    right_m = (v_flat & (x > midline_threshold_m)).unsqueeze(-1).float()
    mid_m = (v_flat & (x.abs() <= midline_threshold_m)).unsqueeze(-1).float()

    left_pool = (hidden * left_m).sum(dim=1) / left_m.sum(dim=1).clamp_min(1.0)
    right_pool = (hidden * right_m).sum(dim=1) / right_m.sum(dim=1).clamp_min(1.0)
    mid_pool = (hidden * mid_m).sum(dim=1) / mid_m.sum(dim=1).clamp_min(1.0)
    lat_feat = torch.cat(
        [left_pool, right_pool, left_pool - right_pool, mid_pool], dim=-1
    )
    return pooled_mean.cpu().numpy(), lat_feat.cpu().numpy()


@torch.no_grad()
def extract_readout_features(
    trunk: nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
    readouts: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Mean-pooled and hemisphere-lateralized features for several readouts.

    One forward pass yields every layer, so scanning ``last``/``mid``/``last2``
    costs the same as reading the final layer alone.  A multi-index readout
    concatenates the layer features per token before pooling.
    """
    readouts = READOUT_SPECS if readouts is None else readouts
    trunk = trunk.to(device).eval()
    acc = {name: {"mean": [], "spatial": []} for name in readouts}
    n = patches.shape[0]
    for start in range(0, n, batch_size):
        p = patches[start : start + batch_size].to(device)
        c = coords[start : start + batch_size].to(device)
        v = valid[start : start + batch_size].to(device)
        states = trunk(p, coords=c, mask=None, valid=v)
        for name, spec in readouts.items():
            idxs = _resolve_readout_layers(len(states), spec)
            hidden = states[idxs[0]].float()
            if len(idxs) > 1:
                hidden = torch.cat([states[i].float() for i in idxs], dim=-1)
            mean_feat, spatial_feat = _pool_representation(hidden, v, c)
            acc[name]["mean"].append(mean_feat)
            acc[name]["spatial"].append(spatial_feat)
    return {
        name: {
            "mean": np.concatenate(acc[name]["mean"], axis=0),
            "spatial": np.concatenate(acc[name]["spatial"], axis=0),
        }
        for name in readouts
    }


def extract_frozen_features(
    trunk: nn.Module,
    patches: torch.Tensor,
    coords: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Final-layer mean-pool (N, H) and lateralized (N, 4*H) representations."""
    feats = extract_readout_features(
        trunk, patches, coords, valid, device=device, batch_size=batch_size,
        readouts={"last": (-1,)},
    )
    return feats["last"]["mean"], feats["last"]["spatial"]


def _fit_predict_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 0,
    reg_c: float = 1.0,
) -> np.ndarray:
    """Standardized L2 logistic regression (sklearn if installed, else PyTorch)."""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_tr = (X_train - mean) / std
    X_te = (X_test - mean) / std

    try:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=float(reg_c), max_iter=1000, random_state=seed)
        clf.fit(X_tr, y_train)
        return clf.predict(X_te)
    except ImportError:
        pass

    torch.manual_seed(seed)
    x_tr_t = torch.from_numpy(X_tr).float()
    y_tr_t = torch.from_numpy(y_train).long()
    x_te_t = torch.from_numpy(X_te).float()
    num_classes = int(y_train.max()) + 1
    head = nn.Linear(X_tr.shape[1], num_classes)
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=100)
    l2_weight = 0.5e-3 / max(float(reg_c), 1e-6)

    def closure():
        opt.zero_grad()
        logits = head(x_tr_t)
        loss = F.cross_entropy(logits, y_tr_t) + l2_weight * head.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return head(x_te_t).argmax(dim=-1).numpy()


def _subject_oof_scores(
    subjects: np.ndarray, labels: np.ndarray, pred: np.ndarray
) -> Dict[str, Dict[str, int]]:
    """Per-subject out-of-fold counts, so paired tests can use subjects as units."""
    out: Dict[str, Dict[str, int]] = {}
    for value in np.unique(subjects):
        mask = subjects == value
        y, p = labels[mask], pred[mask]
        out[str(int(value))] = {
            "n": int(mask.sum()),
            "correct": int((y == p).sum()),
            "n0": int((y == 0).sum()),
            "n1": int((y == 1).sum()),
            "c0": int(((y == 0) & (p == 0)).sum()),
            "c1": int(((y == 1) & (p == 1)).sum()),
        }
    return out


def evaluate_subject_grouped_probe(
    features: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    reg_c: float = 1.0,
    return_oof: bool = False,
) -> Dict[str, Any]:
    """Strict subject-grouped K-fold CV on held-out probe subjects.

    With ``return_oof`` the per-subject out-of-fold predictions are returned as
    counts; each subject is then an independent unit for paired tests instead
    of a 5-fold mean whose folds share most of their training data.
    """
    unique_subjs = sorted(set(subjects.tolist()))
    k = min(int(n_folds), len(unique_subjs))
    if k < 2:
        raise ValueError("Need at least 2 held-out probe subjects for grouped CV")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_subjs)
    folds = np.array_split(shuffled, k)

    oof_pred = np.full(labels.shape, -1, dtype=np.int64)
    ba_scores: List[float] = []
    nba_scores: List[float] = []
    for fold_idx in range(k):
        test_subjs = set(folds[fold_idx].tolist())
        test_mask = np.isin(subjects, list(test_subjs))
        train_mask = ~test_mask
        y_pred = _fit_predict_linear_probe(
            features[train_mask],
            labels[train_mask],
            features[test_mask],
            seed=seed + fold_idx,
            reg_c=reg_c,
        )
        oof_pred[test_mask] = y_pred
        y_true = labels[test_mask]
        nba = normalized_balanced_accuracy(y_true, y_pred, num_classes=2)
        ba = 0.5 + 0.5 * nba
        ba_scores.append(ba)
        nba_scores.append(nba)

    result: Dict[str, Any] = {
        "balanced_accuracy_mean": float(np.mean(ba_scores)),
        "balanced_accuracy_std": float(np.std(ba_scores)),
        "normalized_ba_mean": float(np.mean(nba_scores)),
        "normalized_ba_std": float(np.std(nba_scores)),
        "num_folds": k,
        "num_trials": int(len(labels)),
        "num_subjects": len(unique_subjs),
    }
    if return_oof:
        result["oof_subjects"] = _subject_oof_scores(subjects, labels, oof_pred)
    return result


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _format_markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    """Primary table: MI probes at the last and middle readouts, plus EC/EO.

    The middle layer is reported next to the last one because trained arms peak
    there in every run so far, while random-init references do not.
    """
    lines = [
        "| Arm | Encoder Params | Eff. Rank | Std Min | Online-Target Cos "
        "| MI mean BA (%) | MI spatial last (%) | MI spatial mid (%) "
        "| EC/EO last (%) | EC/EO mid (%) | Δ MI mid BA (pp) vs A0 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    # Per-seed baseline: a multi-seed table must not subtract seed 42's A0 from
    # every arm.  Deltas are in actual balanced-accuracy points (pp); the
    # normalized BA is a separate, class-balanced scaling and is not mixed here.
    baseline_by_seed = {}
    for row in rows:
        if not row["arm"].startswith("A0"):
            continue
        mid = row.get("readouts", {}).get("mid", {}).get("spatial")
        if mid is not None:
            baseline_by_seed[int(row.get("seed", 0))] = mid["balanced_accuracy_mean"]
    fallback_baseline = next(iter(baseline_by_seed.values()), 0.0)
    for row in rows:
        p = row["probe"]
        mi = row.get("readouts", {})
        rest = row.get("rest_readouts", {})

        def _cell(scope: Dict[str, Any], name: str) -> str:
            if name not in scope:
                return "-"
            probe = scope[name]["spatial"]
            return (
                f"{probe['balanced_accuracy_mean'] * 100.0:.2f} ± "
                f"{probe['balanced_accuracy_std'] * 100.0:.2f}"
            )

        t = row.get("train_metrics", {})
        baseline = baseline_by_seed.get(int(row.get("seed", 0)), fallback_baseline)
        delta = (
            mi["mid"]["spatial"]["balanced_accuracy_mean"] - baseline
        ) * 100.0 if "mid" in mi else 0.0
        eff_rank = f"{t['repr_eff_rank']:.1f}" if "repr_eff_rank" in t else "-"
        std_min = f"{t['repr_std_min']:.3f}" if "repr_std_min" in t else "-"
        cos = f"{t['online_target_cos']:.3f}" if "online_target_cos" in t else "-"
        seed = f" s{row['seed']}" if "seed" in row else ""
        lines.append(
            f"| {row['arm']}{seed} "
            f"| {row['budget']['encoder_params']:,} "
            f"| {eff_rank} "
            f"| {std_min} "
            f"| {cos} "
            f"| {p['balanced_accuracy_mean'] * 100.0:.2f} ± {p['balanced_accuracy_std'] * 100.0:.2f} "
            f"| {_cell(mi, 'last')} "
            f"| {_cell(mi, 'mid')} "
            f"| {_cell(rest, 'last')} "
            f"| {_cell(rest, 'mid')} "
            f"| {delta:+.2f} |"
        )
    return "\n".join(lines)


def _format_scan_table(rows: Sequence[Dict[str, Any]]) -> str:
    """Readout scan: MI and eyes-open/closed spatial BA across layers."""
    names = ["last", "mid", "last2"]
    header = (
        "| Arm | "
        + " | ".join(f"MI {n} (%)" for n in names)
        + " | "
        + " | ".join(f"EC/EO {n} (%)" for n in names)
        + " |"
    )
    lines = [header, "| :--- | " + " | ".join([":---:"] * (2 * len(names))) + " |"]
    for row in rows:
        mi = row.get("readouts", {})
        rest = row.get("rest_readouts", {})
        cells = [
            f"{mi[n]['spatial']['balanced_accuracy_mean'] * 100:.2f}" if n in mi else "-"
            for n in names
        ] + [
            f"{rest[n]['spatial']['balanced_accuracy_mean'] * 100:.2f}" if n in rest else "-"
            for n in names
        ]
        lines.append(f"| {row['arm']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="conf/eeg_tiny_ablation.yaml",
        help="Base Tiny pretraining YAML",
    )
    parser.add_argument(
        "--work-dir",
        default="logs/eegmmidb_tiny_ablation",
        help="Working directory for raw cache, 15 s corpus, checkpoints, and reports",
    )
    parser.add_argument(
        "--num-subjects",
        type=int,
        default=30,
        help="Total EEGMMIDB subjects to fetch (default: 30; max clean: 105)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override trainer.max_steps (default: from config YAML)",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[
            "A0_random_init",
            "A1_vicreg",
            "A2_tc_sigreg",
            "A3_tc_sigreg_denoising",
        ],
        choices=list(ABLATION_ARMS.keys()),
        help="Ablation arms to run",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run every arm under several training seeds in one session",
    )
    parser.add_argument(
        "--probe-seed",
        type=int,
        default=42,
        help="Fixed seed for probe folds/CV, independent of training seeds",
    )
    parser.add_argument(
        "--rebuild-corpus",
        action="store_true",
        help="Force rebuilding the 15 s shard corpus even if meta.json exists",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_steps is not None:
        max_steps = int(args.max_steps)
        base_cfg["trainer"]["max_steps"] = max_steps
        base_cfg["scheduler"]["decay_steps"] = max_steps
        base_cfg["scheduler"]["warmup_steps"] = min(
            int(base_cfg["scheduler"].get("warmup_steps", 200)),
            max(10, max_steps // 10),
        )
        base_cfg["trainer"]["save_steps"] = max_steps
        base_cfg["trainer"]["log_interval"] = min(
            int(base_cfg["trainer"].get("log_interval", 10)),
            max(1, max_steps // 5),
        )
    base_cfg["trainer"]["seed"] = int(args.seed)

    work_dir = Path(args.work_dir)
    raw_dir = work_dir / "mne_raw"
    corpus_dir = work_dir / "corpus_15s"
    work_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["data"]["corpus_dir"] = str(corpus_dir)

    train_subjs, val_subjs, probe_subjs = _select_subjects(args.num_subjects, args.seed)
    train_set, val_set, probe_set = set(train_subjs), set(val_subjs), set(probe_subjs)
    if train_set & probe_set or val_set & probe_set or train_set & val_set:
        raise SystemExit(
            "[split] refusing to start: pretrain/val/probe subject sets overlap "
            f"(train∩probe={sorted(train_set & probe_set)}, "
            f"val∩probe={sorted(val_set & probe_set)}, "
            f"train∩val={sorted(train_set & val_set)})"
        )
    print(
        f"[split] seed={args.seed} | pretrain_train={len(train_subjs)} "
        f"| pretrain_val={len(val_subjs)} | heldout_probe={len(probe_subjs)} "
        "| disjoint=verified"
    )

    if any(ABLATION_ARMS[a]["train"] for a in args.arms):
        build_eegmmidb_corpus(
            corpus_dir=corpus_dir,
            raw_dir=raw_dir,
            train_subjects=train_subjs,
            val_subjects=val_subjs,
            runs=ALL_RUNS,
            window_seconds=15.0,
            target_sfreq=256.0,
            rebuild=args.rebuild_corpus,
        )
    else:
        print("[corpus] Skipping pretraining corpus build (no trainable arms requested)")

    patch_len = int(base_cfg["model"]["patch_len"])
    print(f"[probe] Loading held-out Left/Right MI epochs (runs={list(MI_LR_RUNS)})...")
    p_patches, p_coords, p_valid, p_labels, p_subjects = load_probe_dataset(
        probe_subjects=probe_subjs,
        raw_dir=raw_dir,
        runs=MI_LR_RUNS,
        epoch_seconds=4.0,
        target_sfreq=256.0,
        patch_len=patch_len,
    )
    print(
        f"[probe] Loaded {len(p_labels)} trials across {len(set(p_subjects.tolist()))} "
        f"held-out subjects (shape={tuple(p_patches.shape)})"
    )

    device = _resolve_device()
    results: List[Dict[str, Any]] = []

    print(f"[probe] Loading eyes-open/closed rest epochs (runs=[1, 2])...")
    r_patches, r_coords, r_valid, r_labels, r_subjects = load_rest_probe_dataset(
        probe_subjects=probe_subjs,
        raw_dir=raw_dir,
        runs=(1, 2),
        epoch_seconds=4.0,
        target_sfreq=256.0,
        patch_len=patch_len,
    )
    print(
        f"[probe] Loaded {len(r_labels)} rest epochs across "
        f"{len(set(r_subjects.tolist()))} held-out subjects (shape={tuple(r_patches.shape)})"
    )

    def _probe_all(
        feats: Dict[str, Dict[str, np.ndarray]],
        labels: np.ndarray,
        subjects: np.ndarray,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        # Probe folds and probe hyper-parameters are fixed across training seeds,
        # so per-subject OOF differences isolate the representation, not the split.
        return {
            name: {
                "mean": evaluate_subject_grouped_probe(
                    f["mean"], labels, subjects, n_folds=5, seed=args.probe_seed,
                    reg_c=1.0, return_oof=True,
                ),
                "spatial": evaluate_subject_grouped_probe(
                    f["spatial"], labels, subjects, n_folds=5, seed=args.probe_seed,
                    reg_c=0.1, return_oof=True,
                ),
            }
            for name, f in feats.items()
        }

    seeds = [int(value) for value in (args.seeds or [args.seed])]

    def _run_arm(arm_name: str, seed: int) -> None:
        arm_spec = ABLATION_ARMS[arm_name]
        arm_cfg = copy.deepcopy(base_cfg)
        arm_cfg["trainer"]["seed"] = int(seed)
        if arm_spec.get("model"):
            arm_cfg["model"].update(arm_spec["model"])
        if arm_spec.get("masking"):
            arm_cfg["masking"].update(arm_spec["masking"])
        if arm_spec.get("schedule"):
            arm_cfg["schedule"].update(arm_spec["schedule"])
        if arm_spec.get("layer_pattern"):
            arm_cfg["model"]["layer_types"] = layer_pattern(
                str(arm_spec["layer_pattern"]),
                int(arm_cfg["model"]["num_hidden_layers"]),
            )
        arm_cfg["objective"].update(arm_spec["objective"])
        run_name = arm_name if len(seeds) == 1 else f"{arm_name}_seed{seed}"
        arm_cfg["trainer"]["output_dir"] = str(work_dir / "runs" / run_name)
        # Make the seed a true replicate axis: model init, dropout and the masker
        # all draw from global RNG state that earlier arms would otherwise shift.
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        random.seed(int(seed))

        print(f"\n=== Running {arm_name} (seed {seed}) ===")
        train_metrics: Dict[str, float] = {}
        init_snapshot: Dict[str, Any] = {}
        if not arm_spec["train"]:
            m_cfg = dict(arm_cfg["model"])
            m_type = str(m_cfg.pop("model_type", "neobert")).lower()
            base_model = (
                LUNAEGNeoBERT(EEGModelConfig(**m_cfg))
                if m_type == "luna"
                else EEGNeoBERT(EEGModelConfig(**m_cfg))
            )
            trunk = make_random_init_reference(base_model, seed=seed)
        else:
            mask_cfg = arm_cfg.get("masking", {})
            print(
                f"[train] {arm_name}: device={device}, max_steps={arm_cfg['trainer']['max_steps']}, "
                f"stem={arm_cfg['model'].get('stem_type', 'linear')}, "
                f"span={mask_cfg.get('span_choices')} span_prob={mask_cfg.get('span_prob')}, "
                f"fft={arm_cfg['objective'].get('use_fft', False)}, "
                f"layers={''.join(arm_cfg['model'].get('layer_types') or [])}",
                flush=True,
            )
            def _capture_init(model) -> None:
                init_snapshot["trunk"] = copy.deepcopy(model).to("cpu").eval()

            trainer = run_pretraining(arm_cfg, initial_state_hook=_capture_init)
            trunk = trainer.accelerator.unwrap_model(trainer.objective).trunk
            diag = getattr(trainer, "last_diagnostics", None)
            if isinstance(diag, dict):
                for key in ("repr_eff_rank", "repr_std_min", "online_target_cos"):
                    if key in diag and math.isfinite(float(diag[key])):
                        train_metrics[key] = float(diag[key])
            del trainer
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

        budget = count_parameter_budget(trunk)
        mi_feats = extract_readout_features(
            trunk, p_patches, p_coords, p_valid, device=device, batch_size=32
        )
        rest_feats = extract_readout_features(
            trunk, r_patches, r_coords, r_valid, device=device, batch_size=32
        )
        mi_probes = _probe_all(mi_feats, p_labels, p_subjects)
        rest_probes = _probe_all(rest_feats, r_labels, r_subjects)
        matched_init = None
        if init_snapshot:
            init_mi = extract_readout_features(
                init_snapshot["trunk"], p_patches, p_coords, p_valid,
                device=device, batch_size=32,
            )
            init_rest = extract_readout_features(
                init_snapshot["trunk"], r_patches, r_coords, r_valid,
                device=device, batch_size=32,
            )
            matched_init = {
                "readouts": _probe_all(init_mi, p_labels, p_subjects),
                "rest_readouts": _probe_all(init_rest, r_labels, r_subjects),
            }
        probe_res = mi_probes["last"]["mean"]
        spatial_probe_res = mi_probes["last"]["spatial"]
        results.append(
            {
                "arm": arm_name,
                "seed": int(seed),
                "budget": budget,
                "train_metrics": train_metrics,
                "probe": probe_res,
                "spatial_probe": spatial_probe_res,
                "readouts": mi_probes,
                "rest_readouts": rest_probes,
                "rest_probe": rest_probes["last"]["mean"],
                "rest_spatial_probe": rest_probes["last"]["spatial"],
                "matched_init": matched_init,
            }
        )
        rest_sp = rest_probes["last"]["spatial"]
        print(
            f"[{arm_name}] encoder_params={budget['encoder_params']:,} | "
            f"mean BA={probe_res['balanced_accuracy_mean'] * 100:.2f}% "
            f"(norm {probe_res['normalized_ba_mean'] * 100:.2f}%) | "
            f"spatial BA={spatial_probe_res['balanced_accuracy_mean'] * 100:.2f}% "
            f"(norm {spatial_probe_res['normalized_ba_mean'] * 100:.2f}%) | "
            f"EC/EO spatial BA={rest_sp['balanced_accuracy_mean'] * 100:.2f}% | "
            f"mid spatial BA={mi_probes['mid']['spatial']['balanced_accuracy_mean'] * 100:.2f}% | "
            f"last2 spatial BA={mi_probes['last2']['spatial']['balanced_accuracy_mean'] * 100:.2f}%"
        )
        if matched_init is not None:
            init_mid = (
                matched_init["readouts"]["mid"]["spatial"]["balanced_accuracy_mean"] * 100
            )
            print(
                f"[{arm_name}] init-matched MI mid BA={init_mid:.2f}% | "
                f"training gain={mi_probes['mid']['spatial']['balanced_accuracy_mean'] * 100 - init_mid:+.2f}pp"
            )

    for seed in seeds:
        for arm_name in args.arms:
            _run_arm(arm_name, seed)

    md_table = _format_markdown_table(results)
    scan_table = _format_scan_table(results)
    print("\n" + md_table + "\n")
    print(scan_table + "\n")

    summary_payload = {
        "seed": args.seed,
        "seeds": seeds,
        "probe_seed": int(args.probe_seed),
        "num_subjects": args.num_subjects,
        "train_subjects": train_subjs,
        "val_subjects": val_subjs,
        "probe_subjects": probe_subjs,
        "rest_probe_labels": {"0": "eyes_open_run1", "1": "eyes_closed_run2"},
        "results": results,
    }
    (work_dir / "ablation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (work_dir / "ablation_summary.md").write_text(
        md_table + "\n\n" + scan_table + "\n", encoding="utf-8"
    )
    print(f"[done] Saved reports to {work_dir / 'ablation_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
