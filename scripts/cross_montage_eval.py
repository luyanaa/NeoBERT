#!/usr/bin/env python3
"""Zero-training cross-montage evaluation of saved EEG checkpoints.

Loads 64-channel-trained trunks (``model.safetensors`` from a Kaggle ablation
run), rebuilds the 21 held-out probe sets as a standard 19-channel 10-20
montage, and re-runs the frozen linear probes.  Channel subsetting happens
before re-referencing, so the 19-channel data gets its own average reference.

Example::

    .venv/bin/python scripts/cross_montage_eval.py \
        --checkpoint A7_v5=checkpoints/v5/.../A7.../model.safetensors \
        --checkpoint A11_v5=checkpoints/v5/.../A11.../model.safetensors \
        --num-subjects 105 --work-dir logs/cross_montage
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

STANDARD_19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]


def _load_ablation_module():
    path = Path(__file__).with_name("run_eegmmidb_ablation.py")
    spec = importlib.util.spec_from_file_location("abl", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def build_trunk(
    model_cfg: Dict[str, Any],
    checkpoint: Optional[Path],
    seed: int,
    device: torch.device,
):
    from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

    _seed_everything(seed)
    model = EEGNeoBERT(EEGModelConfig(**model_cfg))
    if checkpoint is not None:
        from safetensors.torch import load_file

        state = load_file(str(checkpoint))
        trunk = {
            key[len("trunk.") :]: value
            for key, value in state.items()
            if key.startswith("trunk.")
        }
        if not trunk:
            raise SystemExit(f"[error] no trunk.* tensors in {checkpoint}")
        # strict=True: a checkpoint must describe the whole encoder.  Silent
        # random fill-in would make a "zero-shot" number meaningless.
        model.load_state_dict(trunk, strict=True)
    return model.to(device).eval()


def probe_set(
    abl,
    *,
    probe_subjects: Sequence[int],
    raw_dir: Path,
    patch_len: int,
    channel_subset: Optional[Sequence[str]],
) -> Dict[str, Tuple[torch.Tensor, ...]]:
    mi = abl.load_probe_dataset(
        probe_subjects=probe_subjects,
        raw_dir=raw_dir,
        runs=(4, 8, 12),
        epoch_seconds=4.0,
        target_sfreq=256.0,
        patch_len=patch_len,
        channel_subset=channel_subset,
    )
    rest = abl.load_rest_probe_dataset(
        probe_subjects=probe_subjects,
        raw_dir=raw_dir,
        runs=(1, 2),
        epoch_seconds=4.0,
        target_sfreq=256.0,
        patch_len=patch_len,
        channel_subset=channel_subset,
    )
    return {"mi": mi, "rest": rest}


def evaluate_trunk(
    abl,
    trunk,
    data: Dict[str, Tuple[torch.Tensor, ...]],
    device: torch.device,
    probe_seed: int,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for scope, (patches, coords, valid, labels, subjects) in data.items():
        feats = abl.extract_readout_features(
            trunk, patches, coords, valid, device=device, batch_size=32
        )
        out[scope] = {
            name: {
                "mean": abl.evaluate_subject_grouped_probe(
                    f["mean"], labels, subjects, n_folds=5, seed=probe_seed,
                    reg_c=1.0, return_oof=True,
                ),
                "spatial": abl.evaluate_subject_grouped_probe(
                    f["spatial"], labels, subjects, n_folds=5, seed=probe_seed,
                    reg_c=0.1, return_oof=True,
                ),
            }
            for name, f in feats.items()
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("conf/eeg_tiny_ablation.yaml"))
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--num-subjects", type=int, default=105)
    parser.add_argument("--seed", type=int, default=42, help="Random-init seed for A0")
    parser.add_argument("--probe-seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=Path("logs/cross_montage"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--montages", nargs="+", default=["64", "19"])
    args = parser.parse_args(argv)

    abl = _load_ablation_module()
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_cfg = dict(base_cfg["model"])
    model_cfg.pop("model_type", None)
    model_cfg["stem_type"] = "hybrid"
    patch_len = int(base_cfg["model"]["patch_len"])
    args.work_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.work_dir / "mne_raw"

    checkpoints: Dict[str, Optional[Path]] = {"A0h_random_init": None}
    for item in args.checkpoint:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"[error] expected NAME=PATH, got {item}")
        checkpoints[name] = Path(path)

    _, _, probe_subjects = abl._select_subjects(args.num_subjects, args.seed)
    device = torch.device(args.device) if args.device else abl._resolve_device()

    results: Dict[str, Any] = {
        "num_subjects": args.num_subjects,
        "probe_subjects": [int(s) for s in probe_subjects],
        "probe_seed": args.probe_seed,
        "seed": args.seed,
        "montages": {},
    }
    for montage in args.montages:
        subset = None if str(montage) == "64" else STANDARD_19
        label = "64ch" if subset is None else f"{len(subset)}ch"
        print(f"[montage] building {label} probe sets (subset before re-reference)...")
        data = probe_set(
            abl,
            probe_subjects=probe_subjects,
            raw_dir=raw_dir,
            patch_len=patch_len,
            channel_subset=subset,
        )
        n_mi = data["mi"][0].shape
        n_rest = data["rest"][0].shape
        print(f"[montage] {label}: MI {tuple(n_mi)}, EC/EO {tuple(n_rest)}")
        results["montages"][label] = {}
        for name, path in checkpoints.items():
            trunk = build_trunk(model_cfg, path, args.seed, device)
            probes = evaluate_trunk(abl, trunk, data, device, args.probe_seed)
            results["montages"][label][name] = probes
            mi_mid = probes["mi"]["mid"]["spatial"]["balanced_accuracy_mean"] * 100
            mi_last = probes["mi"]["last"]["spatial"]["balanced_accuracy_mean"] * 100
            ec_last = probes["rest"]["last"]["spatial"]["balanced_accuracy_mean"] * 100
            ec_mid = probes["rest"]["mid"]["spatial"]["balanced_accuracy_mean"] * 100
            print(
                f"  {name:22s} {label}: MI last/mid={mi_last:5.2f}/{mi_mid:5.2f} "
                f"EC/EO last/mid={ec_last:5.2f}/{ec_mid:5.2f}",
                flush=True,
            )

    (args.work_dir / "cross_montage.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    # Markdown summary with the 64 -> 19 drop per arm.
    montage_keys = list(results["montages"])
    lines = [
        "| Arm | Montage | MI last | MI mid | EC/EO last | EC/EO mid |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for name in checkpoints:
        for key in montage_keys:
            p = results["montages"][key][name]
            lines.append(
                f"| {name} | {key} "
                f"| {p['mi']['last']['spatial']['balanced_accuracy_mean'] * 100:.2f} "
                f"| {p['mi']['mid']['spatial']['balanced_accuracy_mean'] * 100:.2f} "
                f"| {p['rest']['last']['spatial']['balanced_accuracy_mean'] * 100:.2f} "
                f"| {p['rest']['mid']['spatial']['balanced_accuracy_mean'] * 100:.2f} |"
            )
    if "64ch" in results["montages"] and "19ch" in results["montages"]:
        lines += ["", "| Arm | Δ MI mid (19−64) | Δ EC/EO last (19−64) |", "| :--- | ---: | ---: |"]
        for name in checkpoints:
            a = results["montages"]["64ch"][name]
            b = results["montages"]["19ch"][name]
            d_mi = (
                b["mi"]["mid"]["spatial"]["balanced_accuracy_mean"]
                - a["mi"]["mid"]["spatial"]["balanced_accuracy_mean"]
            ) * 100
            d_ec = (
                b["rest"]["last"]["spatial"]["balanced_accuracy_mean"]
                - a["rest"]["last"]["spatial"]["balanced_accuracy_mean"]
            ) * 100
            lines.append(f"| {name} | {d_mi:+.2f} | {d_ec:+.2f} |")
    if "64ch" in results["montages"] and "19ch" in results["montages"]:
        import math

        def _ba(counts):
            n0, n1 = counts["n0"], counts["n1"]
            if n0 == 0 or n1 == 0:
                return None
            return 0.5 * (counts["c0"] / n0 + counts["c1"] / n1)

        print("\n[paired] per-subject 19ch - 64ch (same folds, same subjects)")
        lines += ["", "| Arm | Probe | n | Δ (pp) | sd | t | p |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |"]
        for name in checkpoints:
            for scope, readout, kind, label in (
                ("mi", "mid", "spatial", "MI mid"),
                ("mi", "last", "spatial", "MI last"),
                ("rest", "last", "spatial", "EC/EO last"),
            ):
                a = results["montages"]["64ch"][name][scope][readout][kind]["oof_subjects"]
                b = results["montages"]["19ch"][name][scope][readout][kind]["oof_subjects"]
                shared = sorted(set(a) & set(b))
                diffs = []
                for subject in shared:
                    ba_a, ba_b = _ba(a[subject]), _ba(b[subject])
                    if ba_a is not None and ba_b is not None:
                        diffs.append(ba_b - ba_a)
                if len(diffs) < 3:
                    continue
                arr = np.asarray(diffs)
                mean = float(arr.mean())
                sd = float(arr.std(ddof=1))
                t = mean / (sd / math.sqrt(arr.size)) if sd else float("nan")
                if sd:
                    try:
                        from scipy import stats

                        p = float(2.0 * stats.t.sf(abs(t), df=arr.size - 1))
                    except Exception:
                        p = math.erfc(abs(t) / math.sqrt(2))
                else:
                    p = float("nan")
                lines.append(
                    f"| {name} | {label} | {arr.size} | {mean * 100:+.2f} | "
                    f"{sd * 100:.2f} | {t:.2f} | {p:.4f} |"
                )
                print(f"  {name:22s} {label:10s} n={arr.size} Δ={mean*100:+.2f}pp "
                      f"sd={sd*100:.2f} t={t:.2f} p={p:.4f}")

    table = "\n".join(lines)
    (args.work_dir / "cross_montage.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
