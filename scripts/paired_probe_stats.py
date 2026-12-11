#!/usr/bin/env python3
"""Paired per-subject statistics over dumped out-of-fold probe predictions.

Each held-out subject contributes one out-of-fold balanced accuracy per arm and
readout, so subjects (not folds) are the independent unit.  With several
training seeds the per-subject difference is averaged over seeds before the
paired test; per-seed tests are printed too.

Examples::

    .venv/bin/python scripts/paired_probe_stats.py \
        logs/eegmmidb_hardmask_scan/ablation_summary.json \
        --arm A7_tc_sigreg_hybrid_hard_mask \
        --baseline A0_random_init_hybrid_stem

    .venv/bin/python scripts/paired_probe_stats.py \
        logs/eegmmidb_seeds/ablation_summary.json --all-arms
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


def _subject_ba(counts: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    """Balanced accuracy per subject; subjects with one class are dropped."""
    out: Dict[str, float] = {}
    for subject, c in counts.items():
        n0, n1 = int(c["n0"]), int(c["n1"])
        if n0 == 0 or n1 == 0:
            continue
        out[subject] = 0.5 * (c["c0"] / n0 + c["c1"] / n1)
    return out


def _load_rows(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload.get("results", []))
    return rows


def _paired(
    diffs: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Return (mean diff, sd, t, two-sided p) with a normal approximation."""
    n = int(diffs.size)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    if n < 2 or sd == 0.0:
        return mean, sd, float("nan"), float("nan")
    t = mean / (sd / math.sqrt(n))
    p = math.erfc(abs(t) / math.sqrt(2))
    return mean, sd, t, p


def _wilcoxon(diffs: np.ndarray) -> Tuple[float, float]:
    nonzero = diffs[diffs != 0.0]
    if nonzero.size < 6:
        return float("nan"), float("nan")
    try:
        from scipy.stats import wilcoxon

        stat, p = wilcoxon(nonzero)
        return float(stat), float(p)
    except Exception:
        return float("nan"), float("nan")


def _collect(
    rows: Iterable[Dict[str, Any]],
    arm: str,
    baseline: str,
    scope: str,
    readout: str,
    kind: str,
) -> Dict[str, Dict[int, float]]:
    """seed -> subject -> metric for one arm and one baseline."""
    collected: Dict[str, Dict[int, Dict[str, float]]] = {arm: {}, baseline: {}}
    for row in rows:
        name = row["arm"]
        if name not in collected:
            continue
        seed = int(row.get("seed", 0))
        probes = row.get("readouts" if scope == "mi" else "rest_readouts", {})
        if readout not in probes:
            continue
        counts = probes[readout][kind].get("oof_subjects")
        if not counts:
            raise SystemExit(f"[error] {name} has no OOF dump; rerun with return_oof")
        collected[name].setdefault(seed, {}).update(_subject_ba(counts))
    missing = [n for n, v in collected.items() if not v]
    if missing:
        raise SystemExit(f"[error] no rows for {missing}")
    return collected


def _paired_table(
    arm: str,
    baseline: str,
    arm_scores: Dict[int, Dict[str, float]],
    base_scores: Dict[int, Dict[str, float]],
) -> Tuple[str, float, float]:
    seeds = sorted(set(arm_scores) & set(base_scores))
    per_seed: List[str] = []
    subject_diffs: List[float] = []
    paired_subjects: List[str] = []
    for seed in seeds:
        shared = sorted(set(arm_scores[seed]) & set(base_scores[seed]))
        if not shared:
            continue
        diffs = np.array(
            [arm_scores[seed][s] - base_scores[seed][s] for s in shared]
        )
        mean, sd, t, p = _paired(diffs)
        per_seed.append(
            f"  seed {seed}: n={len(shared)} mean={mean * 100:+.2f}pp "
            f"sd={sd * 100:.2f} t={t:.2f} p={p:.4f}"
        )
        subject_diffs.extend(diffs.tolist())
        paired_subjects.append(str(seed))

    if not per_seed:
        raise SystemExit("[error] no overlapping seeds between arms")

    # Average each subject across seeds, then one paired test over subjects.
    per_subject: Dict[str, List[float]] = {}
    for seed in seeds:
        shared = sorted(set(arm_scores[seed]) & set(base_scores[seed]))
        for s in shared:
            per_subject.setdefault(s, []).append(
                arm_scores[seed][s] - base_scores[seed][s]
            )
    diffs = np.array([float(np.mean(v)) for v in per_subject.values()])
    mean, sd, t, p = _paired(diffs)
    w_stat, w_p = _wilcoxon(diffs)
    header = (
        f"{arm} vs {baseline}: n_subjects={len(diffs)} seeds={len(seeds)} "
        f"mean={mean * 100:+.2f}pp sd={sd * 100:.2f} t={t:.2f} p={p:.4f} "
        f"wilcoxon p={w_p:.4f}"
    )
    return "\n".join([header] + per_seed), mean, p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="+", type=Path, help="ablation_summary.json files")
    parser.add_argument("--arm", default=None, help="Trained arm to compare")
    parser.add_argument(
        "--baseline",
        default="A0_random_init_hybrid_stem",
        help="Random-init arm (its own stem variant)",
    )
    parser.add_argument("--all-arms", action="store_true", help="Compare every non-baseline arm")
    parser.add_argument("--scope", choices=["mi", "rest"], default="mi")
    parser.add_argument("--readout", choices=["last", "mid", "last2"], default="mid")
    parser.add_argument("--kind", choices=["spatial", "mean"], default="spatial")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = _load_rows(args.summary)
    arms = sorted({r["arm"] for r in rows})
    if args.all_arms:
        targets = [a for a in arms if a != args.baseline]
    elif args.arm:
        targets = [args.arm]
    else:
        raise SystemExit("specify --arm or --all-arms")

    for arm in targets:
        collected = _collect(rows, arm, args.baseline, args.scope, args.readout, args.kind)
        table, _, _ = _paired_table(
            arm, args.baseline, collected[arm], collected[args.baseline]
        )
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
