"""Evaluation contract: held-out registry, probe protocols, NeuralBench launcher.

Two jobs, both about keeping a number comparable and honest.

**Held-out registry.**  :data:`neobert.eeg.preprocess.DEFAULT_HELD_OUT_DATASETS`
is the code-owned list of corpora that must never reach pretraining.
:func:`expand_heldout` unions it with whatever a corpus YAML declares, so a
config can add exclusions but never remove one.  A YAML that quietly forgets a
benchmark leaks, and the only symptom is an inflated probe score discovered
months later; refusing the narrowing at ingest time turns that into a startup
error.

**Protocols.**  The names follow NeuralBench (``frozen_no-agg_attentive``,
``lpft_no-agg_attentive``) rather than a private taxonomy, because the point of
running them is to place a result next to published ones.  ``no-agg`` means the
probe sees per-token features and learns its own temporal aggregation; without
the suffix the features are mean-pooled over time first.

**Scope.**  This module never imports ``neuralbench``; it builds the argv and
leaves execution to the caller.  The CLI shape follows the Universal Brain
Model README (``neuralbench <device> <subset> -m <model> -w <protocol>...``),
which is a moving external contract: pin the version and re-check the flags
before trusting a report.
"""

from __future__ import annotations

import copy
import hashlib
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch import nn

from .preprocess import DEFAULT_HELD_OUT_DATASETS

__all__ = [
    "PROTOCOLS",
    "NEURALBENCH_DEVICES",
    "expand_heldout",
    "heldout_registry",
    "neuralbench_command",
    "missing_from",
    "count_parameter_budget",
    "make_random_init_reference",
    "lodo_splits",
    "event_sens_at_fa_auc",
    "normalized_balanced_accuracy",
    "brain_age_metrics",
]

#: Probe protocols, cheapest first.  Names match NeuralBench where they overlap.
PROTOCOLS = {
    # Frozen encoder, features mean-pooled over tokens, linear classifier.
    "frozen_linear": "frozen encoder + time-pooled linear probe",
    # Frozen encoder, probe attends over tokens (no pooling before the probe).
    "frozen_no-agg_attentive": "frozen encoder + attentive probe over tokens",
    # Linear probe warmup, then fine-tune the trunk with an attentive head.
    "lpft_no-agg_attentive": "linear probe warmup then fine-tune",
    # Full fine-tune of the trunk and head together from step 0.
    "finetune_full": "full fine-tune",
}

#: Devices NeuralBench dispatches on.
NEURALBENCH_DEVICES = ("eeg", "meg", "ieeg", "fnirs", "fmri")

#: Default protocol pair for a first comparable number.
DEFAULT_PROTOCOLS = ("frozen_no-agg_attentive", "lpft_no-agg_attentive")


def heldout_registry(extra: Optional[Iterable[str]] = None) -> Set[str]:
    """The held-out dataset ids that must never appear in a training split."""
    registry = set(DEFAULT_HELD_OUT_DATASETS)
    if extra is not None:
        registry.update(_normalise(extra))
    return registry


def _normalise(values: Iterable[str]) -> Set[str]:
    return {str(value).strip().lower() for value in values if str(value).strip()}


def missing_from(configured: Iterable[str]) -> Set[str]:
    """Registry entries a corpus config fails to exclude."""
    return heldout_registry() - _normalise(configured)


def expand_heldout(configured: Optional[Iterable[str]] = None) -> Set[str]:
    """Union a configured held-out list with the code-owned registry.

    Returns the safe set for :class:`neobert.eeg.shards.ShardWriter`.  Never
    narrows: a YAML can add exclusions, not remove them.
    """
    if configured is None:
        return heldout_registry()
    return heldout_registry(configured)


def neuralbench_command(
    model: str,
    device: str = "eeg",
    subset: str = "lite",
    protocols: Sequence[str] = DEFAULT_PROTOCOLS,
    checkpoint: Optional[str] = None,
) -> List[str]:
    """Build the ``neuralbench`` argv for one evaluation run.

    ``model`` is the name our encoder is registered under *inside* NeuralBench;
    it is not inferred here because the registration lives in their package.
    """
    if not str(model).strip():
        raise ValueError("model must be the NeuralBench registry name of our encoder")
    if device not in NEURALBENCH_DEVICES:
        raise ValueError(
            f"device must be one of {NEURALBENCH_DEVICES}, got {device!r}"
        )
    protocols = tuple(str(p) for p in protocols)
    if not protocols:
        raise ValueError("at least one protocol is required")
    unknown = [p for p in protocols if p not in PROTOCOLS]
    if unknown:
        raise ValueError(
            f"unknown protocol(s) {unknown}; known: {sorted(PROTOCOLS)}"
        )
    if not str(subset).strip():
        raise ValueError("subset must be non-empty (e.g. 'lite' or 'full')")

    argv = ["neuralbench", str(device), str(subset), "-m", str(model), "-w"]
    argv.extend(protocols)
    if checkpoint is not None:
        if not str(checkpoint).strip():
            raise ValueError("checkpoint must be non-empty when given")
        argv.extend(["--checkpoint", str(checkpoint)])
    return argv


def count_parameter_budget(
    model: nn.Module,
    input_prefixes: Sequence[str] = ("stem", "spd", "input_proj", "patch_embed"),
) -> Dict[str, int]:
    """Split parameter count into encoder trunk vs. input projection/adapter.

    Follows the Universal Brain Model accounting convention where the reported
    model budget refers strictly to ``encoder_params`` so adding multi-device
    or spectral input adapters does not distort trunk scaling comparisons.
    """
    total = 0
    input_proj = 0
    prefixes = tuple(str(p) for p in input_prefixes)
    for name, param in model.named_parameters():
        n = int(param.numel())
        total += n
        head = name.split(".", 1)[0]
        if head in prefixes or any(name.startswith(p + ".") for p in prefixes):
            input_proj += n
    return {
        "encoder_params": total - input_proj,
        "input_proj_params": input_proj,
        "total_params": total,
    }


def _module_seed(seed: int, name: str) -> int:
    """Stable per-module seed so equally named modules init identically.

    ``reset_parameters`` consumes the global RNG, so a stem with extra
    branches would shift every downstream block's draw and turn an
    architecture comparison into a seed comparison.
    """
    digest = hashlib.blake2b(f"{int(seed)}:{name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def make_random_init_reference(model: nn.Module, seed: int = 0) -> nn.Module:
    """Clone ``model`` with fresh random weights, frozen in eval mode.

    Implements NeuroAtlas's unified random-init control to separate genuine
    pretraining gain from architecture + probe capacity.  Weights are drawn
    per module name (``_module_seed``), so two variants that differ only in
    the stem keep identical encoder initialisations.  Bare parameters owned by
    the root (``mask_token``, registers) are construction-time draws and are
    left alone; they are inert when the probe runs with ``mask=None``.
    """
    ref = copy.deepcopy(model)
    state = torch.random.get_rng_state()
    try:
        for name, module in ref.named_modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                torch.manual_seed(_module_seed(seed, name))
                reset()
    finally:
        torch.random.set_rng_state(state)
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    return ref


def lodo_splits(
    dataset_ids: Sequence[str],
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Generate Leave-One-Dataset-Out ``(heldout_ds, train_idx, test_idx)``."""
    arr = np.asarray([str(d) for d in dataset_ids])
    unique = sorted(set(arr.tolist()))
    if len(unique) < 2:
        raise ValueError("lodo_splits requires at least 2 distinct datasets")
    splits: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for ds in unique:
        test_mask = arr == ds
        train_idx = np.nonzero(~test_mask)[0]
        test_idx = np.nonzero(test_mask)[0]
        splits.append((ds, train_idx, test_idx))
    return splits


def normalized_balanced_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: Optional[int] = None,
) -> float:
    """Chance-normalized balanced accuracy ``(BA - 1/K) / (1 - 1/K)`` (NeuroAtlas BCI)."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")
    classes = np.unique(yt)
    k = int(num_classes) if num_classes is not None else int(classes.size)
    if k < 2:
        raise ValueError("num_classes must be >= 2")
    recalls = []
    for c in classes:
        mask = yt == c
        recalls.append(float((yp[mask] == c).mean()))
    ba = float(np.mean(recalls))
    chance = 1.0 / float(k)
    return (ba - chance) / (1.0 - chance)


def brain_age_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    subject_ids: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute NeuroAtlas brain-age MAE, R^2, brain-age gap, and subject MAE."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")
    gap = yp - yt
    mae = float(np.abs(gap).mean())
    ss_res = float(np.sum(gap**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    out: Dict[str, float] = {
        "mae": mae,
        "r2": float(r2),
        "brain_age_gap_mean": float(gap.mean()),
        "brain_age_gap_std": float(gap.std()),
    }
    if subject_ids is not None:
        subjs = np.asarray(subject_ids)
        if subjs.shape[0] != yt.shape[0]:
            raise ValueError("subject_ids length must match y_true")
        subj_errs = []
        for s in np.unique(subjs):
            m = subjs == s
            subj_errs.append(abs(float(yp[m].mean()) - float(yt[m].mean())))
        out["subject_mae"] = float(np.mean(subj_errs))
    return out


def event_sens_at_fa_auc(
    window_scores: Sequence[float],
    window_starts_sec: Sequence[float],
    window_ends_sec: Sequence[float],
    events_sec: Sequence[Tuple[float, float]],
    duration_hours: float,
    max_fa_per_hour: float = 10.0,
    num_thresholds: int = 100,
) -> float:
    """Clinical seizure Event-Sens@FA AUC (NeuroAtlas epilepsy metric).

    Computes event-level sensitivity (fraction of ground-truth seizure intervals
    overlapped by at least one predicted positive window) integrated over
    false-alarm rates in ``[0, max_fa_per_hour]`` and normalized by
    ``max_fa_per_hour`` so the score lies in ``[0, 1]``.
    """
    if duration_hours <= 0.0 or max_fa_per_hour <= 0.0:
        raise ValueError("duration_hours and max_fa_per_hour must be positive")
    scores = np.asarray(window_scores, dtype=np.float64).reshape(-1)
    starts = np.asarray(window_starts_sec, dtype=np.float64).reshape(-1)
    ends = np.asarray(window_ends_sec, dtype=np.float64).reshape(-1)
    if not (scores.shape == starts.shape == ends.shape) or scores.size == 0:
        raise ValueError("window arrays must be non-empty and match in length")
    if len(events_sec) == 0:
        return 0.0

    thresholds = np.unique(
        np.concatenate(
            [
                np.quantile(scores, np.linspace(0.0, 1.0, max(2, int(num_thresholds)))),
                np.array([scores.max() + 1.0]),
            ]
        )
    )[::-1]

    fa_rates: List[float] = []
    sens_vals: List[float] = []
    for thr in thresholds:
        pos = scores >= thr
        p_starts = starts[pos]
        p_ends = ends[pos]
        detected = 0
        for ev_s, ev_e in events_sec:
            if np.any((p_starts < ev_e) & (p_ends > ev_s)):
                detected += 1
        sens = detected / float(len(events_sec))

        if p_starts.size == 0:
            fa_count = 0
        else:
            order = np.argsort(p_starts)
            m_starts = [float(p_starts[order[0]])]
            m_ends = [float(p_ends[order[0]])]
            for idx in order[1:]:
                s, e = float(p_starts[idx]), float(p_ends[idx])
                if s <= m_ends[-1]:
                    m_ends[-1] = max(m_ends[-1], e)
                else:
                    m_starts.append(s)
                    m_ends.append(e)
            fa_count = 0
            for ms, me in zip(m_starts, m_ends):
                if not any((ms < ev_e) and (me > ev_s) for ev_s, ev_e in events_sec):
                    fa_count += 1
        fa_rates.append(fa_count / float(duration_hours))
        sens_vals.append(sens)

    fa_arr = np.asarray(fa_rates, dtype=np.float64)
    sens_arr = np.asarray(sens_vals, dtype=np.float64)
    order = np.argsort(fa_arr)
    fa_arr = fa_arr[order]
    sens_arr = np.maximum.accumulate(sens_arr[order])

    grid_x = [0.0]
    grid_y = [float(sens_arr[0]) if fa_arr[0] <= 0.0 else 0.0]
    for x, y in zip(fa_arr, sens_arr):
        if x <= 0.0:
            grid_y[0] = max(grid_y[0], float(y))
        elif x < max_fa_per_hour:
            grid_x.append(float(x))
            grid_y.append(float(y))
        else:
            y_edge = float(np.interp(max_fa_per_hour, fa_arr, sens_arr))
            grid_x.append(float(max_fa_per_hour))
            grid_y.append(y_edge)
            break
    if grid_x[-1] < max_fa_per_hour:
        grid_x.append(float(max_fa_per_hour))
        grid_y.append(grid_y[-1])

    area = float(np.trapz(grid_y, grid_x)) if hasattr(np, "trapz") else float(np.trapezoid(grid_y, grid_x))
    return float(np.clip(area / float(max_fa_per_hour), 0.0, 1.0))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the evaluation command and the exclusion registry."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="NeuralBench model name")
    parser.add_argument("--device", default="eeg", choices=NEURALBENCH_DEVICES)
    parser.add_argument("--subset", default="lite")
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=list(DEFAULT_PROTOCOLS),
        choices=sorted(PROTOCOLS),
    )
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args(argv)

    command = neuralbench_command(
        model=args.model,
        device=args.device,
        subset=args.subset,
        protocols=args.protocols,
        checkpoint=args.checkpoint,
    )
    print("held-out registry ({}):".format(len(heldout_registry())))
    for name in sorted(heldout_registry()):
        print(f"  {name}")
    print("\nrun:")
    print("  " + " ".join(command))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI wrapper
    sys.exit(main())
