#!/usr/bin/env python3
"""Stage-level timing for the attention-layout presets (F3 / F1 / F0).

Wall-clock differences between F1 and F3 were ~0%, which does not prove the
bottleneck is the stem/FFN.  This profiles one forward (and optionally
backward) pass with hooks on the stem, every encoder layer, and each layer's
attention/FFN, so the compute split is measured rather than assumed.

Example::

    .venv/bin/python scripts/profile_eeg_layouts.py \
        --layouts f3 f1 f0 --device mps --batch 1 --tokens 30 --channels 64
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LAYOUTS = {"f3": "f3", "f1": "f1", "f0": "f0"}


def _load_ablation():
    path = Path(__file__).with_name("run_eegmmidb_ablation.py")
    spec = importlib.util.spec_from_file_location("abl_profile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    def __init__(self, device: torch.device):
        self.device = device
        self.totals: Dict[str, float] = {}
        self._starts: Dict[str, float] = {}

    def start(self, name: str) -> None:
        _sync(self.device)
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> None:
        _sync(self.device)
        self.totals[name] = self.totals.get(name, 0.0) + (
            time.perf_counter() - self._starts.pop(name)
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("conf/eeg_pretraining.yaml"))
    parser.add_argument("--layouts", nargs="+", default=["f3", "f1", "f0"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=30)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args(argv)

    from neobert.eeg.model import EEGModelConfig, EEGNeoBERT

    abl = _load_ablation()
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))["model"]
    base.pop("model_type", None)
    device = torch.device(args.device) if args.device else abl._resolve_device()
    tokens, channels = args.tokens, args.channels

    patches = torch.randn(args.batch, tokens, channels, base["patch_len"], device=device)
    coords = torch.zeros(args.batch, tokens * channels, 4, device=device)
    coords[..., 3] = torch.arange(tokens, device=device).repeat_interleave(channels)
    valid = torch.ones(args.batch, tokens, channels, dtype=torch.bool, device=device)

    print(f"device={device} batch={args.batch} tokens={tokens} channels={channels} "
          f"backward={args.backward}")
    for layout in args.layouts:
        if layout not in LAYOUTS:
            raise SystemExit(f"unknown layout {layout!r}; choose {sorted(LAYOUTS)}")
        cfg = dict(base)
        cfg["layer_types"] = abl.layer_pattern(layout, int(cfg["num_hidden_layers"]))
        model = EEGNeoBERT(EEGModelConfig(**cfg)).to(device).eval()
        timer = Timer(device)

        hooks: List[torch.utils.hooks.RemovableHandle] = []
        hooks.append(model.stem.register_forward_pre_hook(lambda *_: timer.start("stem")))
        hooks.append(model.stem.register_forward_hook(lambda *_: timer.stop("stem")))
        for index, layer in enumerate(model.encoder.layers):
            hooks.append(
                layer.register_forward_pre_hook(
                    lambda *_, i=index: timer.start(f"layer{i}")
                )
            )
            hooks.append(
                layer.register_forward_hook(lambda *_, i=index: timer.stop(f"layer{i}"))
            )
            hooks.append(
                layer.attn.register_forward_pre_hook(lambda *_: timer.start("attn"))
            )
            hooks.append(layer.attn.register_forward_hook(lambda *_: timer.stop("attn")))
            hooks.append(
                layer.ffn.register_forward_pre_hook(lambda *_: timer.start("ffn"))
            )
            hooks.append(layer.ffn.register_forward_hook(lambda *_: timer.stop("ffn")))

        # warm-up (kernel selection / lazy init)
        with torch.set_grad_enabled(args.backward):
            out = model(patches, coords=coords, mask=None, valid=valid)
            if args.backward:
                out[-1].float().square().mean().backward()
                model.zero_grad(set_to_none=True)

        for _ in range(args.steps):
            timer.totals.clear()
            t0 = time.perf_counter()
            _sync(device)
            with torch.set_grad_enabled(args.backward):
                out = model(patches, coords=coords, mask=None, valid=valid)
                if args.backward:
                    out[-1].float().square().mean().backward()
                    model.zero_grad(set_to_none=True)
            _sync(device)
            total = time.perf_counter() - t0
            stage = sum(timer.totals.get(f"layer{i}", 0.0) for i in range(len(model.encoder.layers)))
            print(
                f"[{layout}] step={total * 1e3:7.1f} ms | stem={timer.totals.get('stem', 0) * 1e3:6.1f} "
                f"layers={stage * 1e3:6.1f} (attn={timer.totals.get('attn', 0) * 1e3:5.1f} "
                f"ffn={timer.totals.get('ffn', 0) * 1e3:5.1f}) "
                f"other={max(0.0, total - timer.totals.get('stem', 0) - stage) * 1e3:5.1f}"
            )
        for handle in hooks:
            handle.remove()
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
