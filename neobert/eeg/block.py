"""Factorised spatial / temporal transformer blocks.

The token layout is ``(batch, time_windows, channels, hidden)``.  Spatial
attention runs across channels inside each time window; temporal attention runs
across time windows for each channel.  Both are bidirectional and masked at the
key side only: a masked or padded token never contributes as a key, while its
query still produces an output (needed by the JEPA predictor).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .rope import AxisRoPE, apply_rotary

__all__ = [
    "RMSNorm",
    "SwiGLU",
    "DropPath",
    "LayerScale",
    "LegendreBias",
    "SpatialAttention",
    "TemporalAttention",
    "FullAttention",
    "QueryUnification",
    "HydraTemporalSSM",
    "OscillatoryTemporalSSM",
    "TransformerBlock",
    "HybridStack",
]


# Stochastic depth / per-sample residual dropout, as used by LaBraM
# (modeling_finetune.py:39-52) and imported from timm.
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError("drop_prob must be in [0, 1]")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, device=x.device, dtype=x.dtype).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:
        return f"p={self.drop_prob}"


# LayerScale from LaBraM / BEiT (modeling_finetune.py:188-190).
class LayerScale(nn.Module):
    def __init__(self, dim: int, init: float = 0.1):
        super().__init__()
        self.gamma = nn.Parameter(float(init) * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class RMSNorm(nn.Module):
    """Pre-norm RMSNorm computed in fp32, returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _safe_key_mask(mask: torch.Tensor) -> torch.Tensor:
    """Allow all keys for rows that would otherwise be fully masked.

    A fully masked attention row is undefined and some backends return NaNs.
    Such rows only occur for tokens with no valid context at all, so falling
    back to the mask tokens is harmless and keeps the batch finite.
    """
    if mask.dim() != 2:
        raise ValueError("key mask must be (rows, keys)")
    return mask | ~mask.any(dim=-1, keepdim=True)


class LegendreBias(nn.Module):
    """Learnable pairwise electrode bias from a truncated Legendre expansion.

    SPERA (arXiv:2610.10571, Sec. 3.3) parametrises a function of angular
    electrode separation on the unit sphere:
    ``b_ij = sum_l w_l P_l(e_i · e_j)``.  Initialising all ``w_l`` to zero
    makes the module an identity at the start of training.
    """

    def __init__(self, degree: int = 4):
        super().__init__()
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.degree = int(degree)
        self.weights = nn.Parameter(torch.zeros(self.degree + 1))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.shape[-1] != 4:
            raise ValueError("coords must have 4 columns")
        xyz = coords[..., :3].float()
        norms = xyz.norm(dim=-1, keepdim=True)
        valid_pos = norms.squeeze(-1) > 1e-6
        xyz = xyz / norms.clamp_min(1e-6)
        cosine = (xyz @ xyz.transpose(-1, -2)).clamp(-1.0, 1.0)
        polynomials = [torch.ones_like(cosine), cosine]
        for order in range(2, self.degree + 1):
            polynomials.append(
                (
                    (2 * order - 1) * cosine * polynomials[-1]
                    - (order - 1) * polynomials[-2]
                )
                / order
            )
        weights = self.weights.to(cosine.dtype)
        bias = sum(
            weights[index] * polynomial
            for index, polynomial in enumerate(polynomials)
        )
        pair_valid = valid_pos.unsqueeze(-1) & valid_pos.unsqueeze(-2)
        return bias.masked_fill(~pair_valid, 0.0)


class SpatialAttention(nn.Module):
    """Attention across channels inside each time window."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = False,
        use_legendre: bool = False,
        legendre_degree: int = 4,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        # QK-norm, following LaBraM (modeling_finetune.py:86-89).
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.rope = AxisRoPE(
            self.head_dim,
            axes=(0, 1, 2),
            coord_scale=coord_scale,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.legendre = (
            LegendreBias(legendre_degree) if use_legendre else None
        )
        self.attn_dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, times, channels, hidden = x.shape
        qkv = self.qkv(x).reshape(
            batch * times, channels, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        cos, sin = self.rope(coords.reshape(batch * times, channels, 4))
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
        query = apply_rotary(query, cos, sin)
        key = apply_rotary(key, cos, sin)
        # MPS autocast can leave q/k in fp32 and v in fp16; SDPA requires one
        # dtype.  No-op outside autocast.
        key = key.to(query.dtype)
        value = value.to(query.dtype)
        # MPS fp16 SDPA can return NaNs from SafeSoftmaxBackward when the
        # boolean mask has fully masked temporal rows combined with a sparse
        # spatial key set.  Compute attention in fp32 for the autocast path.
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            query, key, value = query.float(), key.float(), value.float()

        raw_mask = key_valid.reshape(batch * times, channels)
        has_valid = raw_mask.any(dim=-1)
        mask = _safe_key_mask(raw_mask)
        if self.legendre is None:
            attn_mask = mask[:, None, None, :]
        else:
            bias = self.legendre(
                coords.reshape(batch * times, channels, 4)
            ).unsqueeze(1)
            attn_mask = bias.to(query.dtype).masked_fill(
                ~mask[:, None, None, :], float("-inf")
            )
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            with torch.autocast(device_type="mps", enabled=False):
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_dropout if self.training else 0.0,
                )
        else:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        out = out * has_valid[:, None, None, None].to(out.dtype)
        out = out.transpose(1, 2).reshape(batch * times, channels, hidden)
        return self.wo(out.reshape(batch, times, channels, hidden))


class TemporalAttention(nn.Module):
    """Attention across time windows for each channel."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = False,
        window: int = 0,
        dilation: int = 1,
        shift: int = 0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if window < 0:
            raise ValueError("window must be >= 0")
        if dilation < 1:
            raise ValueError("dilation must be >= 1")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.window = int(window)
        self.dilation = int(dilation)
        self.shift = int(shift)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.rope = AxisRoPE(
            self.head_dim,
            axes=(3,),
            coord_scale=coord_scale,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.attn_dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, times, channels, hidden = x.shape
        sequence = x.permute(0, 2, 1, 3).reshape(
            batch * channels, times, hidden
        )
        qkv = self.qkv(sequence).reshape(
            batch * channels, times, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        coords_bc = coords.permute(0, 2, 1, 3).reshape(
            batch * channels, times, 4
        )
        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        cos, sin = self.rope(coords_bc)
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
        query = apply_rotary(query, cos, sin)
        key = apply_rotary(key, cos, sin)
        # Same MPS autocast dtype guard as SpatialAttention.
        key = key.to(query.dtype)
        value = value.to(query.dtype)
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            query, key, value = query.float(), key.float(), value.float()

        raw_mask = key_valid.permute(0, 2, 1).reshape(batch * channels, times)
        has_valid = raw_mask.any(dim=-1)
        mask = _safe_key_mask(raw_mask)
        if self.window > 0:
            # Windowed temporal attention, following S-CEReBrO
            # (arXiv:2607.27913, Sec. 3.2): each query attends to a fixed
            # number of dilated/shifted temporal neighbours.
            half = self.window // 2
            offsets = (
                torch.arange(-half, self.window - half, device=query.device)
                * self.dilation
                + self.shift
            )
            local = torch.zeros(
                times, times, dtype=torch.bool, device=query.device
            )
            index = torch.arange(times, device=query.device)
            for offset in offsets.tolist():
                keys = index + int(offset)
                inside = (keys >= 0) & (keys < times)
                local[index[inside], keys[inside]] = True
            local = local.unsqueeze(0)
            window_mask = mask[:, None, :] & local
            empty_row = ~window_mask.any(dim=-1, keepdim=True)
            window_mask = torch.where(
                empty_row,
                mask[:, None, :].expand_as(window_mask),
                window_mask,
            )
            attn_mask = window_mask[:, None, :, :]
        else:
            attn_mask = mask[:, None, None, :]
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            with torch.autocast(device_type="mps", enabled=False):
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_dropout if self.training else 0.0,
                )
        else:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        out = out * has_valid[:, None, None, None].to(out.dtype)
        out = out.transpose(1, 2).reshape(batch * channels, times, hidden)
        out = out.reshape(batch, channels, times, hidden).permute(0, 2, 1, 3)
        return self.wo(out)


class FullAttention(nn.Module):
    """Global attention over the flattened (time, channel) token grid.

    SPERA (arXiv:2610.10571) interleaves factorised temporal/spatial blocks
    with periodic full-attention blocks so information can cross the two axes.
    The token order is time-major, matching :class:`EEGNeoBERT`.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = False,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.rope = AxisRoPE(
            self.head_dim,
            axes=(0, 1, 2, 3),
            coord_scale=coord_scale,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.attn_dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, times, channels, hidden = x.shape
        tokens = times * channels
        sequence = x.reshape(batch, tokens, hidden)
        qkv = self.qkv(sequence).reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        coords_flat = coords.reshape(batch, tokens, 4)
        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        cos, sin = self.rope(coords_flat)
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
        query = apply_rotary(query, cos, sin)
        key = apply_rotary(key, cos, sin)
        key = key.to(query.dtype)
        value = value.to(query.dtype)
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            query, key, value = query.float(), key.float(), value.float()

        raw_mask = key_valid.reshape(batch, tokens)
        has_valid = raw_mask.any(dim=-1)
        mask = _safe_key_mask(raw_mask)
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            with torch.autocast(device_type="mps", enabled=False):
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=mask[:, None, None, :],
                    dropout_p=self.attn_dropout if self.training else 0.0,
                )
        else:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask[:, None, None, :],
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        out = out * has_valid[:, None, None, None].to(out.dtype)
        out = out.transpose(1, 2).reshape(batch, tokens, hidden)
        return self.wo(out).reshape(batch, times, channels, hidden)


class QueryUnification(nn.Module):
    """LUNA-style learned-query channel unification.

    A small set of learned queries cross-attends to the channel tokens in each
    time window, producing a fixed-size latent set.  Channel queries then
    re-expand the latents back to the original token contract, so the rest of
    the trunk/objective is unchanged.  This is the channel-mixing module from
    LUNA (arXiv:2510.22257, Sec. 3.1), not its full temporal-on-latent
    backbone; the residual output keeps the same ``(B, T, C, H)`` shape.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_queries: int = 8,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        qk_norm: bool = True,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if len(coord_scale) < 3:
            raise ValueError("coord_scale must provide at least (x, y, z) scales")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.queries = nn.Parameter(
            torch.randn(1, num_queries, hidden_size) * 0.02
        )
        self.register_buffer(
            "coord_scale",
            torch.as_tensor(coord_scale[:3], dtype=torch.float32),
        )
        # LUNA uses 3D electrode coordinates scaled to dimensionless head units.
        self.coord = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.encode_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.encode_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.decode_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.decode_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.encode_q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.encode_k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.decode_q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.decode_k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.out = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _attend(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor],
        dropout: float,
        training: bool,
    ) -> torch.Tensor:
        key = key.to(query.dtype)
        value = value.to(query.dtype)
        has_valid = None
        if mask is not None:
            has_valid = mask.any(dim=-1)
            mask = _safe_key_mask(mask)
        if query.device.type == "mps" and torch.is_autocast_enabled("mps"):
            with torch.autocast(device_type="mps", enabled=False):
                out = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=(
                        mask[:, None, None, :] if mask is not None else None
                    ),
                    dropout_p=dropout if training else 0.0,
                )
        else:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=(
                    mask[:, None, None, :] if mask is not None else None
                ),
                dropout_p=dropout if training else 0.0,
            )
        if has_valid is not None:
            out = out * has_valid[:, None, None, None].to(out.dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, times, channels, hidden = x.shape
        flat = x.reshape(batch * times, channels, hidden)
        xyz = coords.reshape(batch * times, channels, 4)[..., :3].float()
        xyz = (xyz / self.coord_scale).to(flat.dtype)
        keys = flat + self.coord(xyz)

        q = self.encode_q(
            self.queries.expand(batch * times, -1, -1)
        ).reshape(batch * times, self.queries.shape[1], self.num_heads, self.head_dim)
        kv = self.encode_kv(keys).reshape(
            batch * times, channels, 2, self.num_heads, self.head_dim
        )
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = q.permute(0, 2, 1, 3)
        if self.encode_q_norm is not None:
            q = self.encode_q_norm(q)
            k = self.encode_k_norm(k)
        if q.device.type == "mps" and torch.is_autocast_enabled("mps"):
            q, k, v = q.float(), k.float(), v.float()
        latents = self._attend(
            q,
            k,
            v,
            key_valid.reshape(batch * times, channels),
            self.dropout.p,
            self.training,
        )
        latents = latents.transpose(1, 2).reshape(
            batch * times, self.queries.shape[1], hidden
        )

        q2 = self.decode_q(keys).reshape(
            batch * times, channels, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        kv2 = self.decode_kv(latents).reshape(
            batch * times, self.queries.shape[1], 2, self.num_heads, self.head_dim
        )
        k2, v2 = kv2.permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.decode_q_norm is not None:
            q2 = self.decode_q_norm(q2)
            k2 = self.decode_k_norm(k2)
        if q2.device.type == "mps" and torch.is_autocast_enabled("mps"):
            q2, k2, v2 = q2.float(), k2.float(), v2.float()
        decoded = self._attend(
            q2,
            k2,
            v2,
            None,
            self.dropout.p,
            self.training,
        )
        decoded = decoded.transpose(1, 2).reshape(
            batch * times, channels, hidden
        )
        decoded = self.out(decoded)
        return decoded.reshape(batch, times, channels, hidden)


class HydraTemporalSSM(nn.Module):
    """Bidirectional SSD / Hydra quasi-separable temporal mixer (Hwang et al., 2024).

    Computes a symmetric bidirectional state-space matrix mixer
    ``Y = ((Q K^T / sqrt(d)) * (L + U) + diag(D)) V`` per channel, where ``L``
    and ``U`` are strictly lower/upper semiseparable decay matrices driven by
    data-dependent negative log-decays.  At masked/padded positions
    (``~key_valid``), ``K``, ``V`` and the diagonal skip are zeroed and the
    log-decay is set to ``0`` (``alpha = 1``), so states pass through hidden
    steps without leaking masked tokens into visible tokens while masked
    queries still read out full bidirectional context for JEPA.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dt_fwd = nn.Linear(hidden_size, num_heads, bias=True)
        self.dt_bwd = nn.Linear(hidden_size, num_heads, bias=True)
        # Initialise decays gently so long-range information flows at step 0.
        nn.init.constant_(self.dt_fwd.bias, -2.0)
        nn.init.constant_(self.dt_bwd.bias, -2.0)
        self.D = nn.Parameter(torch.zeros(num_heads))
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.out_norm = RMSNorm(hidden_size)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        del coords  # Data-dependent step decays handle relative spacing.
        batch, times, channels, hidden = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(batch * channels, times, hidden)
        valid = key_valid.permute(0, 2, 1).reshape(batch * channels, times)

        qkv = self.qkv(seq).reshape(
            batch * channels, times, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        gate = F.silu(self.gate(seq))
        log_a_fwd = -F.softplus(self.dt_fwd(seq)).permute(0, 2, 1)
        log_a_bwd = -F.softplus(self.dt_bwd(seq)).permute(0, 2, 1)

        with torch.autocast(device_type=x.device.type, enabled=False):
            qf, kf, vf = q.float(), k.float(), v.float()
            v_mask = valid[:, None, :, None].to(qf.dtype)
            kf = kf * v_mask
            vf = vf * v_mask

            # Masked/padded steps have zero decay (alpha=1) so state passes
            # through cleanly without depending on masked token values.
            a_mask = valid[:, None, :]
            laf = log_a_fwd.float().masked_fill(~a_mask, 0.0)
            lab = log_a_bwd.float().masked_fill(~a_mask, 0.0)

            cs_fwd = torch.cumsum(laf, dim=-1)
            cs_bwd = torch.cumsum(lab.flip(-1), dim=-1).flip(-1)

            idx = torch.arange(times, device=x.device)
            strict_lower = idx[:, None] > idx[None, :]
            strict_upper = idx[:, None] < idx[None, :]

            # Mask before exp so positive off-triangle diffs never overflow.
            diff_fwd = (cs_fwd.unsqueeze(-1) - cs_fwd.unsqueeze(-2)).masked_fill(
                ~strict_lower, float("-inf")
            )
            diff_bwd = (cs_bwd.unsqueeze(-1) - cs_bwd.unsqueeze(-2)).masked_fill(
                ~strict_upper, float("-inf")
            )
            decay = diff_fwd.exp() + diff_bwd.exp()

            scores = (qf @ kf.transpose(-1, -2)) / math.sqrt(self.head_dim)
            weights = scores * decay
            y = weights @ vf + self.D.float().view(1, -1, 1, 1) * vf

        out = y.to(seq.dtype).transpose(1, 2).reshape(
            batch * channels, times, hidden
        )
        out = self.dropout(self.out_norm(out) * gate)
        out = out.reshape(batch, channels, times, hidden).permute(0, 2, 1, 3)
        return self.wo(out)


class OscillatoryTemporalSSM(nn.Module):
    """Bidirectional continuous-time oscillatory SSM (LinOSS / complex LRU).

    Models each head as a damped harmonic oscillator bank evaluated directly on
    continuous timestamp differences ``dt = (t_i - t_j) / coord_scale[3]``:
    ``K_h(dt) = exp(-gamma_h |dt|) * exp(i * omega_h * dt)``.
    Masked/padded keys are zeroed before mixing so they never leak into visible
    tokens, while masked queries still receive continuous-time oscillatory
    interpolation from visible context.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0.0 < min_wavelength < max_wavelength:
            raise ValueError("wavelengths must satisfy 0 < min < max")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.time_scale = float(coord_scale[3])

        wavelengths = torch.logspace(
            math.log10(min_wavelength), math.log10(max_wavelength), num_heads
        )
        init_omega = 2.0 * math.pi / wavelengths
        self.log_omega = nn.Parameter(init_omega.log())
        # Softplus(-1.5) ~= 0.20 damping per unit time scale.
        self.log_gamma = nn.Parameter(torch.full((num_heads,), -1.5))

        self.in_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.out_norm = RMSNorm(hidden_size)
        self.wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, times, channels, hidden = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(batch * channels, times, hidden)
        valid = key_valid.permute(0, 2, 1).reshape(batch * channels, times)
        t_pos = coords.permute(0, 2, 1, 3).reshape(batch * channels, times, 4)[
            ..., 3
        ]

        uv = self.in_proj(seq).reshape(
            batch * channels, times, 2, self.num_heads, self.head_dim
        )
        u_re, u_im = uv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        gate = F.silu(self.gate(seq))

        with torch.autocast(device_type=x.device.type, enabled=False):
            ure, uim = u_re.float(), u_im.float()
            v_mask = valid[:, None, :, None].to(ure.dtype)
            ure = ure * v_mask
            uim = uim * v_mask

            t_scaled = t_pos.float() / self.time_scale
            dt = t_scaled.unsqueeze(-1) - t_scaled.unsqueeze(-2)  # (B*C, T, T)
            abs_dt = dt.abs().unsqueeze(1)  # (B*C, 1, T, T)
            dt_h = dt.unsqueeze(1)

            gamma = F.softplus(self.log_gamma.float()).view(1, -1, 1, 1)
            omega = self.log_omega.float().exp().view(1, -1, 1, 1)
            envelope = (-gamma * abs_dt).exp()
            phase = omega * dt_h
            k_re = envelope * phase.cos()
            k_im = envelope * phase.sin()

            # Normalise by sqrt(valid_count) so variance stays bounded with T.
            norm = valid.sum(dim=-1).clamp_min(1).float().sqrt().view(-1, 1, 1, 1)
            y_re = (k_re @ ure - k_im @ uim) / norm
            y_im = (k_im @ ure + k_re @ uim) / norm
            y = torch.cat(
                (
                    y_re.transpose(1, 2).reshape(batch * channels, times, hidden),
                    y_im.transpose(1, 2).reshape(batch * channels, times, hidden),
                ),
                dim=-1,
            )

        out = self.out_proj(y.to(seq.dtype))
        out = self.dropout(self.out_norm(out) * gate)
        out = out.reshape(batch, channels, times, hidden).permute(0, 2, 1, 3)
        return self.wo(out)


class TransformerBlock(nn.Module):
    """Pre-norm residual block with one mixer kind and SwiGLU."""

    def __init__(
        self,
        kind: str,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = False,
        layer_scale_init: float = 0.0,
        drop_path_rate: float = 0.0,
        conv_kernel: int = 0,
        window: int = 0,
        dilation: int = 1,
        shift: int = 0,
        use_legendre: bool = False,
        legendre_degree: int = 4,
        use_query_unification: bool = False,
        num_queries: int = 8,
    ):
        super().__init__()
        if kind not in ("s", "t", "f", "h", "o"):
            raise ValueError(
                "block kind must be 's' (spatial), 't' (temporal), "
                "'f' (full), 'h' (hydra SSM) or 'o' (oscillatory SSM)"
            )
        if conv_kernel and kind != "t":
            raise ValueError("depthwise temporal conv is only valid for 't' blocks")
        if kind == "s" and use_query_unification:
            if use_legendre:
                raise ValueError(
                    "use_legendre is not supported with query unification"
                )
            attention = QueryUnification
        else:
            attention = {
                "s": SpatialAttention,
                "t": TemporalAttention,
                "f": FullAttention,
                "h": HydraTemporalSSM,
                "o": OscillatoryTemporalSSM,
            }[kind]
        self.kind = kind
        attention_kwargs = dict(
            hidden_size=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            coord_scale=coord_scale,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
            qk_norm=qk_norm,
        )
        if kind == "t":
            attention_kwargs.update(
                window=window, dilation=dilation, shift=shift
            )
        elif kind == "s":
            if use_query_unification:
                attention_kwargs = dict(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_queries=num_queries,
                    dropout=dropout,
                    coord_scale=coord_scale,
                    qk_norm=qk_norm,
                )
            else:
                attention_kwargs.update(
                    use_legendre=use_legendre,
                    legendre_degree=legendre_degree,
                )
        elif kind == "h":
            attention_kwargs = dict(
                hidden_size=hidden_size,
                num_heads=num_heads,
                dropout=dropout,
                qk_norm=qk_norm,
            )
        elif kind == "o":
            attention_kwargs = dict(
                hidden_size=hidden_size,
                num_heads=num_heads,
                dropout=dropout,
                coord_scale=coord_scale,
                min_wavelength=min_wavelength,
                max_wavelength=max_wavelength,
            )
        self.attn = attention(**attention_kwargs)
        self.norm_attn = RMSNorm(hidden_size, norm_eps)
        self.norm_ffn = RMSNorm(hidden_size, norm_eps)
        self.ffn = SwiGLU(hidden_size, intermediate_size)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)
        # LayerScale / DropPath from LaBraM (modeling_finetune.py:172-210).
        self.attn_scale = (
            LayerScale(hidden_size, layer_scale_init)
            if layer_scale_init > 0
            else nn.Identity()
        )
        self.ffn_scale = (
            LayerScale(hidden_size, layer_scale_init)
            if layer_scale_init > 0
            else nn.Identity()
        )
        self.drop_path = DropPath(drop_path_rate)
        # Depthwise temporal conv, as in the Conformer used by brain2qwerty
        # (brain2qwerty_v2/config/model_config.py: depthwise_conv_kernel_size=17)
        # and granite's block_type="conformer".
        if conv_kernel > 0:
            if conv_kernel % 2 == 0:
                raise ValueError("conv_kernel must be odd")
            self.norm_conv = RMSNorm(hidden_size, norm_eps)
            self.conv = nn.Conv1d(
                hidden_size,
                hidden_size,
                kernel_size=conv_kernel,
                padding=conv_kernel // 2,
                groups=hidden_size,
                bias=False,
            )
            self.conv_dropout = nn.Dropout(dropout)
            self.conv_scale = (
                LayerScale(hidden_size, layer_scale_init)
                if layer_scale_init > 0
                else nn.Identity()
            )
        else:
            self.norm_conv = None
            self.conv = None
            self.conv_dropout = None
            self.conv_scale = None

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.drop_path(
            self.attn_scale(
                self.attn_dropout(
                    self.attn(self.norm_attn(x), coords, key_valid)
                )
            )
        )
        if self.conv is not None:
            batch, times, channels, hidden = x.shape
            y = self.norm_conv(x)
            y = y.masked_fill(~key_valid.unsqueeze(-1), 0.0)
            y = y.permute(0, 2, 3, 1).reshape(
                batch * channels, hidden, times
            )
            y = self.conv(y)
            y = y.reshape(batch, channels, hidden, times).permute(
                0, 3, 1, 2
            )
            x = x + self.drop_path(self.conv_scale(self.conv_dropout(y)))
        x = x + self.drop_path(
            self.ffn_scale(self.ffn_dropout(self.ffn(self.norm_ffn(x))))
        )
        return x


class HybridStack(nn.Module):
    """Stack blocks according to ``layer_types`` and return every layer output."""

    def __init__(
        self,
        layer_types: Sequence[str],
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = False,
        layer_scale_init: float = 0.0,
        drop_path_rate: float = 0.0,
        conv_kernel: int = 0,
        temporal_window: int = 0,
        temporal_dilations: Sequence[int] = (1, 2, 4),
        temporal_shifts: Sequence[int] = (0, 1, -1),
        use_legendre: bool = False,
        legendre_degree: int = 4,
        use_query_unification: bool = False,
        num_queries: int = 8,
    ):
        super().__init__()
        if not layer_types:
            raise ValueError("layer_types must not be empty")
        if temporal_window < 0:
            raise ValueError("temporal_window must be >= 0")
        if not temporal_dilations or any(d < 1 for d in temporal_dilations):
            raise ValueError("temporal_dilations must be positive")
        if not temporal_shifts:
            raise ValueError("temporal_shifts must not be empty")
        self.temporal_window = int(temporal_window)
        layers = []
        temporal_index = 0
        for kind in layer_types:
            if kind == "t":
                dilation = int(
                    temporal_dilations[
                        temporal_index % len(temporal_dilations)
                    ]
                )
                shift = int(
                    temporal_shifts[temporal_index % len(temporal_shifts)]
                )
                temporal_index += 1
            else:
                dilation = 1
                shift = 0
            layers.append(
                TransformerBlock(
                    kind,
                    hidden_size,
                    num_heads,
                    intermediate_size,
                    dropout=dropout,
                    norm_eps=norm_eps,
                    coord_scale=coord_scale,
                    min_wavelength=min_wavelength,
                    max_wavelength=max_wavelength,
                    qk_norm=qk_norm,
                    layer_scale_init=layer_scale_init,
                    drop_path_rate=drop_path_rate,
                    conv_kernel=conv_kernel if kind == "t" else 0,
                    window=temporal_window if kind == "t" else 0,
                    dilation=dilation,
                    shift=shift,
                    use_legendre=use_legendre,
                    legendre_degree=legendre_degree,
                    use_query_unification=use_query_unification,
                    num_queries=num_queries,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> list[torch.Tensor]:
        states = []
        for layer in self.layers:
            x = layer(x, coords, key_valid)
            states.append(x)
        return states
