"""Per-token rotary position embeddings over continuous coordinates.

There is no position table.  Each head-dimension pair gets an angle
``theta = coord_axis / scale_axis * omega``, and the pairs are partitioned
across axes so the dot product of two rotated tokens depends only on the
per-axis coordinate differences (translation invariance in space and time).

Spatial attention uses axes ``(0, 1, 2)``; temporal attention uses axis ``(3,)``.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from torch import nn

__all__ = ["AxisRoPE", "apply_rotary"]


class AxisRoPE(nn.Module):
    """Build cos/sin bands for a subset of the 4 coordinate axes."""

    def __init__(
        self,
        head_dim: int,
        axes: Sequence[int] = (0, 1, 2),
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
    ):
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError("head_dim must be even and >= 2")
        if not axes:
            raise ValueError("axes must not be empty")
        if len(coord_scale) != 4:
            raise ValueError("coord_scale must provide one value per axis")
        if not 0.0 < min_wavelength < max_wavelength:
            raise ValueError("wavelengths must satisfy 0 < min < max")

        axes = tuple(int(axis) for axis in axes)
        if any(axis < 0 or axis > 3 for axis in axes):
            raise ValueError("axis indices must be in [0, 3]")
        if len(set(axes)) != len(axes):
            raise ValueError("axes must be distinct")

        pairs = head_dim // 2
        base, remainder = divmod(pairs, len(axes))
        axis_ids = []
        omega = []
        for index, axis in enumerate(axes):
            count = base + (1 if index < remainder else 0)
            if count == 0:
                continue
            wavelengths = torch.logspace(
                math.log10(min_wavelength), math.log10(max_wavelength), count
            )
            omega.append(2.0 * math.pi / wavelengths)
            axis_ids.append(torch.full((count,), axis, dtype=torch.long))

        self.register_buffer("axis_ids", torch.cat(axis_ids))
        self.register_buffer("omega", torch.cat(omega))
        self.register_buffer(
            "coord_scale", torch.as_tensor(coord_scale, dtype=torch.float32)
        )
        self.head_dim = head_dim
        self.axes = axes
        self.pairs = int(self.axis_ids.numel())

    def forward(
        self, coords: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` of shape ``coords.shape[:-1] + (pairs,)``."""
        if coords.shape[-1] != 4:
            raise ValueError("coords must have 4 columns (x, y, z, t)")
        scaled = coords.float() / self.coord_scale
        angles = scaled[..., self.axis_ids] * self.omega
        return angles.cos(), angles.sin()


def apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate adjacent pairs of ``x``; ``cos``/``sin`` broadcast over heads."""
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape")
    if x.shape[-1] != 2 * cos.shape[-1]:
        raise ValueError("cos/sin last dimension must be half of x")
    dtype = x.dtype
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    first, second = pairs.unbind(dim=-1)
    rotated = torch.stack(
        (first * cos - second * sin, first * sin + second * cos), dim=-1
    )
    return rotated.flatten(-2).to(dtype)
