"""Objective heads for the EEG backbone.

The pretraining objective is split from the trunk on purpose.  Every head here
is token-wise (except :class:`Pooler` / :class:`LinearProbe`, which consume
pooled features), so ``head(hidden[mask])`` and ``head(hidden)[mask]`` are
numerically identical.  That gather contract keeps masked-only supervision
cheap on 5k-token sequences.

Coordinate convention: ``coords`` is ``(..., 4)`` with ``(x, y, z)`` in metres
in a canonical head frame and ``t`` in seconds relative to the window centre.
``flow_time`` is the CFM interpolation time in ``[0, 1]``.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .block import RMSNorm, TransformerBlock

__all__ = [
    "grad_reverse",
    "FourierFeatures",
    "LatentPredictor",
    "SummaryPredictor",
    "PatchDecoder",
    "CFMHead",
    "ProjectionHead",
    "Pooler",
    "StimulusHead",
    "SubjectAdversary",
    "LinearProbe",
    "vicreg_loss",
    "sigreg_loss",
    "DiCTTransform",
    "dict_loss",
    "stimulus_loss",
    "make_patch_window",
    "weighted_reconstruction_loss",
    "pinball_loss",
    "QuantileDecoder",
    "FFTMagnitudeHead",
]


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Identity forward, ``-alpha`` scaled gradient backward."""
    return _GradientReversal.apply(x, alpha)


def _select_tokens(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Gather token rows selected by ``mask`` (shape ``x.shape[:-1]``)."""
    if mask is None:
        return x
    if mask.dtype != torch.bool:
        raise TypeError("mask must be a boolean tensor")
    if x.dim() < 2 or mask.shape != x.shape[:-1]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} does not match token shape "
            f"{tuple(x.shape[:-1])}"
        )
    return x[mask]


class FourierFeatures(nn.Module):
    """Fixed sin/cos features for continuous coordinates.

    ``scales`` maps each physical axis to a dimensionless coordinate, so one
    geometric wavelength bank (``min_wavelength`` .. ``max_wavelength``) covers
    both space and time.  Output is ``(..., dim)`` with values in ``[-1, 1]``.
    """

    def __init__(
        self,
        dim: int,
        num_axes: int = 4,
        scales: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
    ):
        super().__init__()
        if num_axes < 1 or dim % (2 * num_axes) != 0:
            raise ValueError(
                f"dim={dim} must be divisible by 2 * num_axes={2 * num_axes}"
            )
        if len(scales) != num_axes:
            raise ValueError("scales must provide one value per axis")
        if not 0.0 < min_wavelength < max_wavelength:
            raise ValueError("wavelengths must satisfy 0 < min < max")

        bands = dim // (2 * num_axes)
        wavelengths = torch.logspace(
            math.log10(min_wavelength), math.log10(max_wavelength), bands
        )
        self.register_buffer("freqs", 2.0 * math.pi / wavelengths)
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32))
        self.dim = dim
        self.num_axes = num_axes
        self.bands = bands

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.shape[-1] != self.num_axes:
            raise ValueError(
                f"expected {self.num_axes} coordinate axes, got {coords.shape[-1]}"
            )
        # Keep the trig in fp32: fp16 angles alias badly above |theta| ~ 100.
        scaled = coords.float() / self.scales
        angles = scaled.unsqueeze(-1) * self.freqs
        return torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)


class LatentPredictor(nn.Module):
    """Bottleneck predictor for one JEPA depth (JEPA-style narrow predictor)."""

    def __init__(
        self,
        hidden_size: int = 448,
        predictor_size: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, predictor_size),
            nn.GELU(),
            nn.Linear(predictor_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, hidden: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.dropout(self.mlp(self.norm(_select_tokens(hidden, mask))))


class SummaryPredictor(nn.Module):
    """Temporal transformer over per-window summaries.

    EEGPT's predictor consumes context summaries plus mask tokens for target
    time patches and predicts summaries for *all* time patches
    (``pretrain/modeling_pretraining.py:518-658``).  Reusing the temporal block
    keeps the time RoPE and the key-side masking consistent with the trunk.
    """

    def __init__(
        self,
        hidden_size: int = 448,
        num_heads: int = 8,
        intermediate_size: Optional[int] = None,
        depth: int = 2,
        dropout: float = 0.0,
        coord_scale: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
        qk_norm: bool = True,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        intermediate_size = (
            2 * hidden_size
            if intermediate_size is None
            else int(intermediate_size)
        )
        if intermediate_size < 1:
            raise ValueError("intermediate_size must be positive")
        self.hidden_size = int(hidden_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, hidden_size))
        self.blocks = nn.ModuleList(
            TransformerBlock(
                "t",
                hidden_size,
                num_heads,
                intermediate_size,
                dropout=dropout,
                coord_scale=coord_scale,
                min_wavelength=min_wavelength,
                max_wavelength=max_wavelength,
                qk_norm=qk_norm,
                layer_scale_init=0.0,
            )
            for _ in range(depth)
        )
        self.norm = RMSNorm(hidden_size)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self,
        summaries: torch.Tensor,
        coords: torch.Tensor,
        target_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if summaries.dim() != 3:
            raise ValueError("summaries must be (batch, time_windows, hidden)")
        batch, times, hidden = summaries.shape
        if hidden != self.hidden_size:
            raise ValueError("summary hidden size does not match the predictor")
        if coords.dim() == 3:
            coords = coords.unsqueeze(2)
        if tuple(coords.shape) != (batch, times, 1, 4):
            raise ValueError("coords must be (batch, time_windows, 4)")
        if target_time is None:
            target_time = torch.zeros(
                batch, times, dtype=torch.bool, device=summaries.device
            )
        else:
            if target_time.dtype != torch.bool:
                raise TypeError("target_time must be a boolean tensor")
            if tuple(target_time.shape) != (batch, times):
                raise ValueError("target_time must be (batch, time_windows)")
            target_time = target_time.to(summaries.device)

        x = summaries.unsqueeze(2)
        mask = self.mask_token.expand(batch, times, 1, hidden)
        x = torch.where(target_time[:, :, None, None], mask, x)
        # Target windows are queries only; context summaries are the keys.
        key_valid = (~target_time)[:, :, None]
        for block in self.blocks:
            x = block(x, coords, key_valid)
        return self.norm(x).squeeze(2)


class PatchDecoder(nn.Module):
    """Magi-style raw patch decoder, applied to masked tokens only."""

    def __init__(
        self,
        hidden_size: int = 448,
        patch_len: int = 32,
        expansion: int = 2,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * expansion),
            nn.GELU(),
            nn.Linear(hidden_size * expansion, patch_len),
        )

    def forward(
        self, hidden: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.decoder(self.norm(_select_tokens(hidden, mask)))


class CFMHead(nn.Module):
    """Conditional flow-matching head over token-aligned patches.

    ``forward`` predicts the velocity ``x1 - x0`` at interpolation time
    ``flow_time``; ``sample`` integrates it with Euler steps.  Conditioning is
    the token feature plus Fourier features of the electrode coordinate and the
    flow time, so the head stays aware of montage geometry while it decodes.
    """

    def __init__(
        self,
        hidden_size: int = 448,
        patch_len: int = 32,
        coord_dim: int = 64,
        flow_time_dim: int = 16,
        flow_hidden: int = 512,
        coord_scales: Sequence[float] = (0.09, 0.09, 0.09, 1.0),
        min_wavelength: float = 0.125,
        max_wavelength: float = 8.0,
    ):
        super().__init__()
        if flow_time_dim % 2 != 0:
            raise ValueError("flow_time_dim must be even")
        self.patch_len = patch_len
        self.coord_features = FourierFeatures(
            coord_dim,
            4,
            coord_scales,
            min_wavelength=min_wavelength,
            max_wavelength=max_wavelength,
        )
        self.flow_features = FourierFeatures(flow_time_dim, 1, (1.0,))
        self.norm = nn.LayerNorm(hidden_size)
        self.cond_proj = nn.Linear(
            hidden_size + coord_dim + flow_time_dim, flow_hidden
        )
        self.x_proj = nn.Linear(patch_len, flow_hidden, bias=False)
        self.velocity = nn.Sequential(
            nn.GELU(),
            nn.Linear(flow_hidden, flow_hidden),
            nn.GELU(),
            nn.Linear(flow_hidden, patch_len),
        )

    def _expand_flow_time(
        self, flow_time: torch.Tensor, target: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        flow_time = torch.as_tensor(flow_time, device=device, dtype=torch.float32)
        if flow_time.dim() == 0:
            return flow_time.expand(target)
        if tuple(flow_time.shape) == tuple(target):
            return flow_time
        if flow_time.dim() == len(target) - 1 and tuple(flow_time.shape) == tuple(
            target[:-1]
        ):
            return flow_time.unsqueeze(-1).expand(target)
        return torch.broadcast_to(flow_time, target)

    def forward(
        self,
        hidden: torch.Tensor,
        coords: torch.Tensor,
        x_t: torch.Tensor,
        flow_time: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target = tuple(hidden.shape[:-1])
        flow = self._expand_flow_time(flow_time, target, hidden.device)
        if mask is not None:
            hidden = _select_tokens(hidden, mask)
            coords = _select_tokens(coords, mask)
            x_t = _select_tokens(x_t, mask)
            flow = flow[mask]

        dtype = hidden.dtype
        cond = torch.cat(
            (
                self.norm(hidden),
                self.coord_features(coords).to(dtype),
                self.flow_features(flow.unsqueeze(-1)).to(dtype),
            ),
            dim=-1,
        )
        return self.velocity(self.cond_proj(cond) + self.x_proj(x_t.to(dtype)))

    @torch.no_grad()
    def sample(
        self,
        hidden: torch.Tensor,
        coords: torch.Tensor,
        steps: int = 4,
    ) -> torch.Tensor:
        """Euler integration from ``x0 ~ N(0, I)`` to a patch sample."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        shape = (*hidden.shape[:-1], self.patch_len)
        x = torch.randn(shape, device=hidden.device, dtype=torch.float32)
        flow_shape = tuple(hidden.shape[:-1])
        dt = 1.0 / steps
        for step in range(steps):
            flow = torch.full(
                flow_shape, step * dt, device=hidden.device, dtype=torch.float32
            )
            x = x + self.forward(hidden, coords, x, flow).float() * dt
        return x.to(hidden.dtype)


class ProjectionHead(nn.Module):
    """Contrastive projection with the v1 final LayerNorm restored."""

    def __init__(
        self, hidden_size: int = 448, projection_size: int = 256
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, projection_size),
            nn.LayerNorm(projection_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Pooler(nn.Module):
    """Masked mean pool + linear + tanh (Magi-compatible)."""

    def __init__(self, hidden_size: int = 448):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.Tanh()

    def forward(
        self, hidden: torch.Tensor, valid: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if hidden.dim() != 3:
            raise ValueError("hidden must be (batch, tokens, hidden)")
        if valid is None:
            pooled = hidden.mean(dim=1)
        else:
            if valid.shape != hidden.shape[:2]:
                raise ValueError("valid must be (batch, tokens)")
            weights = valid.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.activation(self.dense(pooled))


class StimulusHead(nn.Module):
    """Predict frozen stimulus-embedding features from the pooled brain latent.

    The targets are produced offline by frozen extractors (text, speech, image,
    video encoders) and cached next to the corpus, so this head never sees the
    stimulus itself and adds no new data requirement to the trunk.  Predicting
    them alongside masked reconstruction is what ties a brain latent to
    semantics instead of to waveform statistics alone.

    The output width is the extractor feature width concatenated across
    modalities, so it is deliberately *not* ``hidden_size``; it is the only head
    here whose parameter count scales with an external model's embedding size.

    ``loss_type="cosine"`` is the default because extractor feature scales differ
    by orders of magnitude across modalities; cosine removes that scale and only
    asks for the right direction.
    """

    def __init__(
        self,
        hidden_size: int = 448,
        stimulus_dim: int = 5120,
        intermediate_size: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be >= 1")
        if stimulus_dim < 1:
            raise ValueError("stimulus_dim must be >= 1")
        intermediate = (
            hidden_size if intermediate_size is None else int(intermediate_size)
        )
        if intermediate < 1:
            raise ValueError("intermediate_size must be >= 1")
        self.hidden_size = int(hidden_size)
        self.stimulus_dim = int(stimulus_dim)
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate, self.stimulus_dim),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        if pooled.dim() != 2:
            raise ValueError("pooled must be (batch, hidden)")
        if pooled.shape[-1] != self.hidden_size:
            raise ValueError(
                f"pooled width {pooled.shape[-1]} does not match {self.hidden_size}"
            )
        return self.mlp(self.norm(pooled))


def stimulus_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "cosine",
) -> torch.Tensor:
    """Align a predicted stimulus embedding with a frozen extractor target."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {tuple(prediction.shape)} and target "
            f"{tuple(target.shape)} must have the same shape"
        )
    if loss_type == "cosine":
        return 1.0 - F.cosine_similarity(
            prediction.float(), target.float(), dim=-1
        ).mean()
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(prediction.float(), target.float())
    raise ValueError("loss_type must be 'cosine' or 'smooth_l1'")


class SubjectAdversary(nn.Module):
    """GRL subject/dataset classifier used as an invariance regulariser."""

    def __init__(
        self,
        hidden_size: int = 448,
        num_subjects: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_subjects),
        )

    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return self.classifier(grad_reverse(self.norm(x), alpha))


class LinearProbe(nn.Module):
    """Frozen-trunk linear probe.  ``normalize`` adds a LayerNorm on features."""

    def __init__(
        self,
        hidden_size: int = 448,
        num_classes: int = 2,
        normalize: bool = False,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size) if normalize else nn.Identity()
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.norm(x))


def vicreg_loss(
    features: torch.Tensor,
    var_coeff: float = 1.0,
    cov_coeff: float = 0.04,
    eps: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """VICReg variance + covariance terms for anti-collapse.

    Always computed in fp32: the fp16 variance of normalised features
    underflows, and the covariance update disappears below the half ulp.
    """
    x = features.float()
    if x.dim() > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        zero = x.sum() * 0.0
        return {"loss": zero, "var": zero, "cov": zero}

    centered = x - x.mean(dim=0, keepdim=True)
    # ``centered`` is already zero-mean; computing the second moment directly
    # avoids a redundant mean pass and bypasses PyTorch 2.5 MPS ``.var()``
    # reduction NaNs on variable-length masked token batches.
    var = centered.pow(2).mean(dim=0).clamp_min(0.0)
    std = torch.sqrt(var + eps)
    var_loss = F.relu(1.0 - std).mean()

    cov = (centered.t() @ centered) / (x.shape[0] - 1)
    # Out-of-place diagonal masking avoids MPS in-place strided view bugs.
    diag_mask = torch.eye(x.shape[1], device=x.device, dtype=torch.bool)
    cov_off = cov.masked_fill(diag_mask, 0.0)
    cov_loss = cov_off.pow(2).sum() / x.shape[1]

    return {
        "loss": var_coeff * var_loss + cov_coeff * cov_loss,
        "var": var_loss,
        "cov": cov_loss,
    }

def make_patch_window(length: int, kind: str = "triangular") -> torch.Tensor:
    """Mean-one weights for overlapping patch losses.

    Follows granite PatchTST-FM ``_make_patch_window``
    (tsfm_public/models/patchtst_fm/modeling_patchtst_fm.py:219-245): adjacent
    patches overlap 50%, so edge samples get half weight and the overlap is not
    counted twice.
    """
    if length < 1:
        raise ValueError("length must be >= 1")
    if length == 1:
        return torch.ones(1, 1)
    if kind == "rectangular":
        weights = torch.ones(length)
    elif kind == "triangular":
        half = length / 2.0
        weights = torch.tensor(
            [1.0 - abs(i - (half - 0.5)) / half for i in range(length)]
        )
    elif kind == "hamming":
        weights = torch.tensor(
            [
                0.54 - 0.46 * math.cos(2.0 * math.pi * i / (length - 1))
                for i in range(length)
            ]
        )
    else:
        raise ValueError("kind must be 'triangular', 'hamming' or 'rectangular'")
    weights = weights / weights.mean()
    return weights.view(1, length)


def weighted_reconstruction_loss(
    error: torch.Tensor,
    target: torch.Tensor,
    patch_weight: Optional[torch.Tensor] = None,
    content_alpha: float = 0.0,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Patch-window weighted error plus BrainBERT-style content-aware term.

    ``error`` and ``target`` are ``(tokens, patch)``.  The content-aware term
    follows BrainBERT (criterions/pretrain_masked_criterion.py:20-35): add
    ``alpha * L1`` on high-amplitude targets, here on squared error.
    """
    if error.shape != target.shape:
        raise ValueError("error and target must have the same shape")
    if patch_weight is not None:
        weights = patch_weight.to(device=error.device, dtype=error.dtype)
        base = (error * weights).sum() / (
            weights.sum() * max(error.shape[0], 1)
        )
    else:
        base = error.mean()
    if content_alpha > 0:
        high = target.abs() > threshold
        if bool(high.any()):
            high_loss = (error * high).sum() / high.sum().clamp_min(1)
            base = base + float(content_alpha) * high_loss
    return base


def pinball_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    quantiles: torch.Tensor,
    reduction: str = "none",
) -> torch.Tensor:
    """Quantile (pinball) loss; ``predictions`` is ``(..., patch, quantiles)``."""
    if predictions.shape[-1] != quantiles.numel():
        raise ValueError("quantile count mismatch")
    error = targets.unsqueeze(-1) - predictions
    q = quantiles.to(device=error.device, dtype=error.dtype)
    q = q.view(*([1] * (error.ndim - 1)), -1)
    loss = torch.maximum(q * error, (q - 1.0) * error)
    if reduction == "none":
        return loss.mean(dim=-1)
    return loss.mean()


class QuantileDecoder(nn.Module):
    """Pinball-regression decoder, a robust alternative to CFM.

    Mirrors granite PatchTST-FM's quantile reconstruction head
    (modeling_patchtst_fm.py:431-486), reduced to a handful of quantiles.
    """

    def __init__(
        self,
        hidden_size: int = 448,
        patch_len: int = 32,
        num_quantiles: int = 5,
        expansion: int = 2,
    ):
        super().__init__()
        if num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2")
        self.patch_len = int(patch_len)
        self.num_quantiles = int(num_quantiles)
        self.norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * expansion),
            nn.GELU(),
            nn.Linear(
                hidden_size * expansion, self.patch_len * self.num_quantiles
            ),
        )

    def forward(
        self, hidden: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        out = self.decoder(self.norm(_select_tokens(hidden, mask)))
        return out.reshape(
            *out.shape[:-1], self.patch_len, self.num_quantiles
        )


class FFTMagnitudeHead(nn.Module):
    """Predict the log-magnitude spectrum of a patch.

    Spectral targets are more robust than point-wise waveforms, following
    LaBraM's amplitude/angle VQ target (modeling_vqnsp.py:149-176) and
    BrainBERT's STFT magnitude front-end (preprocessors/stft.py:26-56).
    """

    def __init__(
        self,
        hidden_size: int = 448,
        patch_len: int = 32,
        n_fft: Optional[int] = None,
        expansion: int = 2,
    ):
        super().__init__()
        self.n_fft = int(patch_len if n_fft is None else n_fft)
        self.n_bins = self.n_fft // 2 + 1
        self.norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * expansion),
            nn.GELU(),
            nn.Linear(hidden_size * expansion, self.n_bins),
        )

    def forward(
        self, hidden: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.decoder(self.norm(_select_tokens(hidden, mask)))


def sigreg_loss(
    features: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    temporally_centered: bool = True,
    num_slices: int = 64,
    num_knots: int = 17,
    t_max: float = 3.0,
    bandwidth: float = 1.0,
) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularizer (LeJEPA / LeWM Epps-Pulley test).

    Projects batch representations onto ``num_slices`` random unit 1D directions
    and matches each 1D empirical characteristic function to ``N(0, 1)`` via
    Gaussian-weighted quadrature.  Always evaluated in fp32.

    When ``temporally_centered=True`` and ``features`` has a time axis
    (``(B, T, D)`` or ``(B, T, C, D)``), subtracts the valid per-series
    temporal mean along ``dim=1`` before flattening (Temporally Centered
    SIGReg), preventing multi-domain/multi-subject cluster compression while
    preserving full-rank anti-collapse.
    """
    if num_slices < 1:
        raise ValueError("num_slices must be >= 1")
    if num_knots < 2:
        raise ValueError("num_knots must be >= 2")
    if t_max <= 0.0 or bandwidth <= 0.0:
        raise ValueError("t_max and bandwidth must be positive")

    x = features.float()
    mask = None
    if valid is not None:
        mask = valid.to(device=x.device, dtype=torch.bool)
        if mask.shape != x.shape[:-1]:
            mask = mask.reshape(x.shape[:-1])

    if temporally_centered and x.dim() >= 3 and x.shape[1] > 1:
        if mask is None:
            mean_t = x.mean(dim=1, keepdim=True)
        else:
            w = mask.unsqueeze(-1).to(x.dtype)
            mean_t = (x * w).sum(dim=1, keepdim=True) / w.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        x = x - mean_t

    if mask is not None:
        x = x[mask]
    else:
        x = x.reshape(-1, x.shape[-1])

    if x.shape[0] < 2:
        return x.sum() * 0.0

    dim = x.shape[-1]
    directions = torch.randn(dim, num_slices, device=x.device, dtype=torch.float32)
    directions = F.normalize(directions, dim=0)
    proj = x @ directions  # (N, M)

    knots = torch.linspace(0.0, float(t_max), int(num_knots), device=x.device)
    target_cf = torch.exp(-0.5 * knots.pow(2))
    weights = torch.exp(-0.5 * (knots / float(bandwidth)).pow(2))
    trap = torch.ones_like(knots)
    trap[0] = 0.5
    trap[-1] = 0.5
    dt = float(t_max) / float(num_knots - 1)
    quad = weights * trap * dt

    angles = proj.unsqueeze(-1) * knots.view(1, 1, -1)
    emp_real = angles.cos().mean(dim=0)
    emp_imag = angles.sin().mean(dim=0)
    diff_sq = (emp_real - target_cf.view(1, -1)).pow(2) + emp_imag.pow(2)
    return (diff_sq * quad.view(1, -1)).sum(dim=-1).mean()


class DiCTTransform(nn.Module):
    """Parameter-free Dictionary-based Convolution Transformation (EEG-X).

    Projects 1D patches ``(..., L)`` into a structured multi-dilation feature
    space using fixed random zero-mean unit-norm convolutional kernels.  Within
    each group and time step, kernels compete and the strongest response wins,
    giving a reconstruction space robust to small phase shifts and amplitude
    jitter without adding learnable parameters.
    """

    def __init__(
        self,
        num_groups: int = 8,
        kernels_per_group: int = 8,
        kernel_size: int = 9,
        dilations: Sequence[int] = (1, 2, 4),
        seed: int = 0,
    ):
        super().__init__()
        if num_groups < 1 or kernels_per_group < 1:
            raise ValueError("num_groups and kernels_per_group must be >= 1")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        dilations = tuple(int(d) for d in dilations)
        if not dilations or any(d < 1 for d in dilations):
            raise ValueError("dilations must be positive integers")

        self.num_groups = int(num_groups)
        self.kernels_per_group = int(kernels_per_group)
        self.kernel_size = int(kernel_size)
        self.dilations = dilations

        gen = torch.Generator().manual_seed(int(seed))
        for idx, _ in enumerate(dilations):
            weight = torch.randn(
                self.num_groups * self.kernels_per_group,
                1,
                self.kernel_size,
                generator=gen,
                dtype=torch.float32,
            )
            weight = weight - weight.mean(dim=-1, keepdim=True)
            weight = weight / weight.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.register_buffer(f"kernels_{idx}", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        length = x.shape[-1]
        flat = x.float().reshape(-1, 1, length)
        feats = []
        for idx, dilation in enumerate(self.dilations):
            weight = getattr(self, f"kernels_{idx}").to(
                device=flat.device, dtype=torch.float32
            )
            pad = dilation * (self.kernel_size - 1) // 2
            resp = F.conv1d(flat, weight, padding=pad, dilation=dilation)
            resp = resp.reshape(
                flat.shape[0], self.num_groups, self.kernels_per_group, length
            )
            winners = resp.max(dim=2).values
            feats.append(winners)
        out = torch.cat(feats, dim=1)
        return out.reshape(*orig_shape, out.shape[1], length)


def dict_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    transform: DiCTTransform,
) -> torch.Tensor:
    """MSE reconstruction loss in the fixed DiCT feature space."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    pred_feat = transform(prediction.float())
    with torch.no_grad():
        target_feat = transform(target.float())
    return F.mse_loss(pred_feat, target_feat)
