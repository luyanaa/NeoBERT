"""Formal EEG pretraining entry point.

``python train.py +experiment=eeg_pretraining`` only reaches the original NLP
NeoBERT pipeline; EEG pretraining lives in :mod:`neobert.eeg.pipeline`.  This
module is the documented entry point::

    python -m neobert.eeg.train --config conf/eeg_pretraining.yaml
    python -m neobert.eeg.train --config conf/eeg_pretraining.yaml --dry-run

Distributed execution is delegated to 🤗 Accelerate (DDP / DeepSpeed ZeRO-2
come from ``accelerate launch`` and the trainer's checkpoint directory), so the
same command works for one GPU, multi-GPU and resumed runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

import yaml


def _coerce(value: str) -> Any:
    """Parse CLI values as YAML so lists, floats and bools keep their type."""
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def _apply_override(cfg: Dict[str, Any], item: str) -> None:
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise SystemExit(f"[error] --set expects KEY=VALUE, got {item!r}")
    node: Any = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = _coerce(raw)


def _validate(cfg: Dict[str, Any]) -> None:
    required = ("model", "objective", "masking", "schedule", "optimizer", "scheduler", "trainer", "data")
    missing = [section for section in required if section not in cfg]
    if missing:
        raise SystemExit(f"[error] config is missing sections: {missing}")
    if int(cfg["trainer"].get("max_steps", 0)) < 1:
        raise SystemExit("[error] trainer.max_steps must be >= 1")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("conf/eeg_pretraining.yaml"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build model/objective/masker and report the recipe without training",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise SystemExit(f"[error] {args.config} did not parse to a mapping")
    for item in args.set:
        _apply_override(cfg, item)
    if args.max_steps is not None:
        cfg["trainer"]["max_steps"] = int(args.max_steps)
    _validate(cfg)

    if args.dry_run:
        from accelerate import Accelerator

        from .trainer import build_trainer

        accelerator = Accelerator(mixed_precision="no")
        trainer = build_trainer(cfg, accelerator=accelerator)
        objective = trainer.objective
        trunk = getattr(objective, "trunk", None)
        params = sum(p.numel() for p in trunk.parameters()) if trunk is not None else -1
        masker = trainer.masker
        print(
            f"[dry-run] model={cfg['model'].get('model_type', 'neobert')} "
            f"stem={cfg['model'].get('stem_type')} trunk_params={params:,}",
            flush=True,
        )
        print(
            f"[dry-run] masking span={masker.span_choices} "
            f"p(span/channel/bilateral/spatial)="
            f"{masker.span_prob:.2f}/{masker.channel_prob:.2f}/"
            f"{masker.bilateral_prob:.2f}/{masker.spatial_prob:.2f} "
            f"channel_consistent={masker.channel_consistent}",
            flush=True,
        )
        print(
            f"[dry-run] objective jepa={cfg['objective'].get('jepa_weight')} "
            f"sigreg={cfg['objective'].get('sigreg_weight')} "
            f"vicreg={cfg['objective'].get('vicreg_weight')} "
            f"max_steps={cfg['trainer'].get('max_steps')}",
            flush=True,
        )
        return 0

    from .pipeline import run_pretraining

    run_pretraining(cfg)
    print("[done] EEG pretraining finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
