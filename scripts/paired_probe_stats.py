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
    n_boot: int = 10_000,
    seed: int = 0,
) -> Tuple[float, float, float, float, Tuple[float, float], float]:
    """Paired statistics over subjects.

    Returns (mean, sd, t, two-sided Student-t p, bootstrap 95% CI, sign-flip
    permutation p).  The t distribution has n-1 degrees of freedom: with 21
    subjects the normal approximation overstates significance for small n.
    """
    n = int(diffs.size)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    if n < 2 or sd == 0.0:
        return mean, sd, float("nan"), float("nan"), (mean, mean), float("nan")
    t = mean / (sd / math.sqrt(n))
    try:
        from scipy import stats

        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    except Exception:  # scipy unavailable: normal fallback, flagged by caller
        p = math.erfc(abs(t) / math.sqrt(2))

    rng = np.random.default_rng(seed)
    boots = rng.choice(diffs, size=(n_boot, n), replace=True).mean(axis=1)
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, n))
    perm = (signs * diffs).mean(axis=1)
    p_perm = float((1 + int((np.abs(perm) >= abs(mean)).sum())) / (n_boot + 1))
    return mean, sd, t, p, ci, p_perm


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
    ni_margin: Optional[float] = None,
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
        mean, sd, t, p, ci, p_perm = _paired(diffs)
        per_seed.append(
            f"  seed {seed}: n={len(shared)} mean={mean * 100:+.2f}pp "
            f"sd={sd * 100:.2f} t={t:.2f} p_t={p:.4f} "
            f"CI95=[{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}] p_perm={p_perm:.4f}"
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
    mean, sd, t, p, ci, p_perm = _paired(diffs)
    w_stat, w_p = _wilcoxon(diffs)
    header = (
        f"{arm} vs {baseline}: n_subjects={len(diffs)} seeds={len(seeds)} "
        f"mean={mean * 100:+.2f}pp sd={sd * 100:.2f} t={t:.2f} p_t={p:.4f} "
        f"CI95=[{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}] "
        f"p_perm={p_perm:.4f} wilcoxon p={w_p:.4f}"
    )
    if ni_margin is not None:
        rng = np.random.default_rng(1)
        boots = rng.choice(diffs, size=(10_000, diffs.size), replace=True).mean(axis=1)
        lower_one_sided = float(np.percentile(boots, 5.0)) * 100.0
        passed = lower_one_sided > -abs(float(ni_margin))
        header += (
            f" | NI margin={ni_margin:.2f}pp lower95={lower_one_sided:+.2f}pp "
            f"{'PASS' if passed else 'FAIL'}"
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
    parser.add_argument(
        "--ni-margin",
        type=float,
        default=None,
        help="Non-inferiority margin in percentage points; reports a one-sided "
        "95%% lower bound for (arm - baseline) and pass/fail against -margin",
    )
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
            arm, args.baseline, collected[arm], collected[args.baseline],
            ni_margin=args.ni_margin,
        )
        print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
