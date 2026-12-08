"""EMA target encoder with fp32 master weights.

The momentum copy is kept in fp32 even when the online model runs under fp16
AMP.  At momentum 0.999 a single update is often smaller than one fp16 ulp, so
an fp16 target silently quantises to the fp16 grid instead of averaging.  The
copy is initialised from the online module, frozen, and updated with
``target = m * target + (1 - m) * online`` after every optimizer step.

All ranks start from the same weights and apply the same deterministic update
to DDP-synced online weights, so no broadcast is required.  Under DeepSpeed
ZeRO-2 the online ``parameters()`` are fp16 working copies; pass the fp32
master parameters explicitly via ``params=`` (e.g. ``safe_get_full_fp32_param``)
to keep the target exact.
"""

from __future__ import annotations

import copy
import math
from typing import Iterable, Optional

import torch
from torch import nn

__all__ = ["EMATarget"]


class EMATarget(nn.Module):
    """Frozen, fp32, EMA-updated copy of an encoder.

    Build the copy before wrapping the online module in DDP/DeepSpeed: the
    snapshot is taken at construction time.  Parameters are EMA-updated;
    buffers are copied once and left alone (the trunk uses parameter-only
    normalisation, so there are no running statistics to maintain).
    """

    def __init__(
        self,
        module: nn.Module,
        momentum: float = 0.999,
        final_momentum: Optional[float] = None,
        schedule: str = "cosine",
    ):
        super().__init__()
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must be in [0, 1]")
        if final_momentum is None:
            final_momentum = momentum
        if not momentum <= final_momentum <= 1.0:
            raise ValueError("final_momentum must be in [momentum, 1]")
        if schedule not in ("cosine", "linear"):
            raise ValueError("schedule must be 'cosine' or 'linear'")

        self.base_momentum = float(momentum)
        self.final_momentum = float(final_momentum)
        self.schedule = str(schedule)

        self.module = copy.deepcopy(module)
        self.module.float()
        self.module.eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.module.eval()
        return self

    def _apply(self, fn, recurse: bool = True):
        """Allow device transfers while preserving exact fp32 master weights.

        Probe ``fn`` on an empty dummy tensor to discover any target device
        without first casting EMA weights through fp16/bf16 (which would
        permanently truncate fp32 mantissa bits).
        """
        def _keep_fp32(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.is_floating_point():
                probe = fn(
                    torch.empty(0, device=tensor.device, dtype=torch.float32)
                )
                if isinstance(probe, torch.Tensor):
                    return tensor.to(device=probe.device, dtype=torch.float32)
                return tensor.float()
            return fn(tensor)

        return super()._apply(_keep_fp32, recurse=recurse)

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def momentum_at(self, step: int, total_steps: Optional[int] = None) -> float:
        """Ramp from ``base_momentum`` to ``final_momentum``.

        ``linear`` matches EEGPT (0.996 -> 1.0); ``cosine`` is the previous
        default and keeps the update gentler in the second half.
        """
        if total_steps is None or total_steps <= 0:
            return self.base_momentum
        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        if self.schedule == "linear":
            weight = progress
        else:
            weight = 0.5 * (1.0 - math.cos(math.pi * progress))
        return self.base_momentum + (
            self.final_momentum - self.base_momentum
        ) * weight

    @torch.no_grad()
    def update(
        self,
        online: Optional[nn.Module] = None,
        params: Optional[Iterable[torch.Tensor]] = None,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> float:
        """Update the target and return the momentum used.

        Provide either ``online`` (a module) or ``params`` (an iterable in the
        same order as ``self.module.parameters()``).  ``params`` is the escape
        hatch for ZeRO-2, where ``online.parameters()`` are fp16 workspaces.
        """
        if (online is None) == (params is None):
            raise ValueError("provide exactly one of online= or params=")

        if params is not None:
            online_params = list(params)
        else:
            online_params = list(online.parameters())

        target_params = list(self.module.parameters())
        if len(online_params) != len(target_params):
            raise ValueError(
                f"expected {len(target_params)} parameters, got "
                f"{len(online_params)}"
            )

        momentum = (
            self.momentum_at(step, total_steps)
            if step is not None
            else self.base_momentum
        )
        for source, target in zip(online_params, target_params):
            target.mul_(momentum).add_(
                source.detach().to(device=target.device, dtype=torch.float32),
                alpha=1.0 - momentum,
            )
        return momentum

    def extra_repr(self) -> str:
        parameter = next(self.module.parameters(), None)
        dtype = parameter.dtype if parameter is not None else "n/a"
        return (
            f"momentum={self.base_momentum}->{self.final_momentum}, "
            f"dtype={dtype}"
        )
