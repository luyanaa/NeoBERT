"""Token stem: patch projection and optional SPD covariance whitening."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["SPDWhitening", "PatchStem"]


class SPDWhitening(nn.Module):
    """Whiten the channel covariance inside every time window.

    The whitening matrix is ``(Cov + eps I)^(-1/2)`` computed in fp32.  With
    ``residual=True`` the result is ``x + mix * (white - x)`` and ``mix`` starts
    at zero, so the layer is an identity until training moves it.  Set
    ``residual=False`` for immediate whitening (the A4 ablation).
    """

    def __init__(self, eps: float = 1e-5, residual: bool = True):
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)
        self.residual = bool(residual)
        self.mix = nn.Parameter(torch.zeros(1)) if residual else None

    def forward(
        self, x: torch.Tensor, grid: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("x must be (batch, time_windows, channels, patch)")
        batch, times, channels, patch = x.shape
        if grid is not None and tuple(grid) != (times, channels):
            raise ValueError("grid does not match the tensor layout")
        if channels <= 1 or patch <= 1:
            return x

        z = x.float()
        covariance = z @ z.transpose(-1, -2) / patch
        eye = torch.eye(channels, device=z.device, dtype=z.dtype)
        covariance = covariance + self.eps * eye
        # Zeroed (masked/padded) channels decouple from active channels but
        # share the exact eigenvalue ``eps``, which causes degenerate 1/(l_i-l_j)
        # gradients in eigh backward when >=2 channels are zeroed.  Give each
        # zero channel a distinct, well-separated diagonal entry so its
        # eigenvector stays canonical and its whitened output remains zero.
        zero_ch = z.detach().abs().sum(dim=-1) == 0
        if bool(zero_ch.any()):
            diag_boost = (
                1.0
                + torch.arange(1, channels + 1, device=z.device, dtype=z.dtype)
                * 1e-3
            )
            diag_shift = torch.where(
                zero_ch,
                diag_boost.view(1, 1, channels) - self.eps,
                torch.zeros_like(zero_ch, dtype=z.dtype),
            )
            covariance = covariance + torch.diag_embed(diag_shift)
        if covariance.device.type == "mps":
            # MPS has no eigh kernel (torch 2.5).  Fall back to CPU for the
            # eigendecomposition; the small C x C matrices keep this bounded,
            # and the graph crosses back to MPS for the whitening matmul.
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
            eigenvalues = eigenvalues.clamp_min(self.eps).to(z.device)
            eigenvectors = eigenvectors.to(z.device)
        else:
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            eigenvalues = eigenvalues.clamp_min(self.eps)
        inverse_sqrt = (eigenvectors * eigenvalues.rsqrt().unsqueeze(-2)) @ (
            eigenvectors.transpose(-1, -2)
        )
        white = inverse_sqrt @ z
        if self.mix is not None:
            white = z + self.mix * (white - z)
        return white.to(x.dtype)


class PatchStem(nn.Module):
    """Project ``(batch, tokens, patch)`` to hidden states.

    ``stem_type`` selects the per-patch front-end:
    - ``"linear"``: single linear projection (default, backward compatible).
    - ``"multiscale"``: linear projection + parallel multi-scale 1D conv
      branches (kernels 3, 7, 15) with mean/max pooling inside each patch.
    - ``"spectral"``: linear projection + log-FFT magnitude branch.
    - ``"hybrid"``: linear + multi-scale 1D conv + log-FFT magnitude.

    All variants operate strictly token-wise so masked or padded tokens never
    leak across time windows or channels.
    """

    def __init__(
        self,
        patch_len: int = 32,
        hidden_size: int = 448,
        use_spd: bool = False,
        spd_eps: float = 1e-5,
        spd_residual: bool = True,
        dropout: float = 0.0,
        # EEGPT PatchNormEmbed (pretrain/modeling_pretraining.py:323-362):
        # layer-normalise each patch before the linear projection.
        patch_norm: bool = False,
        stem_type: str = "linear",
        conv_kernels: Tuple[int, ...] = (3, 7, 15),
    ):
        super().__init__()
        if patch_len < 1:
            raise ValueError("patch_len must be positive")
        if stem_type not in ("linear", "multiscale", "spectral", "hybrid"):
            raise ValueError(
                "stem_type must be 'linear', 'multiscale', 'spectral' or 'hybrid'"
            )
        if not conv_kernels or any(k < 1 or k % 2 == 0 for k in conv_kernels):
            raise ValueError("conv_kernels must contain positive odd integers")
        self.patch_len = int(patch_len)
        self.stem_type = str(stem_type)
        self.spd = (
            SPDWhitening(eps=spd_eps, residual=spd_residual) if use_spd else None
        )
        self.patch_norm = bool(patch_norm)
        self.proj = nn.Linear(patch_len, hidden_size)

        if self.stem_type in ("multiscale", "hybrid"):
            branch_ch = max(8, hidden_size // (len(conv_kernels) * 4))
            self.conv_branches = nn.ModuleList(
                nn.Conv1d(1, branch_ch, kernel_size=int(k), padding=int(k) // 2)
                for k in conv_kernels
            )
            self.conv_proj = nn.Linear(
                2 * len(conv_kernels) * branch_ch, hidden_size, bias=False
            )
        else:
            self.conv_branches = None
            self.conv_proj = None

        if self.stem_type in ("spectral", "hybrid"):
            n_bins = self.patch_len // 2 + 1
            self.spec_norm = nn.LayerNorm(n_bins)
            self.spec_proj = nn.Linear(n_bins, hidden_size, bias=False)
        else:
            self.spec_norm = None
            self.spec_proj = None

        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, tokens: torch.Tensor, grid: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        if tokens.dim() != 3:
            raise ValueError("tokens must be (batch, tokens, patch)")
        batch, num_tokens, patch = tokens.shape
        if patch != self.patch_len:
            raise ValueError(
                f"patch_len={patch} does not match stem config {self.patch_len}"
            )
        if self.spd is not None:
            if grid is None:
                raise ValueError("grid=(time_windows, channels) is required for SPD")
            times, channels = grid
            if times * channels != num_tokens:
                raise ValueError("grid does not match the token count")
            tokens = self.spd(
                tokens.reshape(batch, times, channels, patch), grid
            ).reshape(batch, num_tokens, patch)
        if self.patch_norm:
            tokens = F.layer_norm(tokens, (patch,))

        hidden = self.proj(tokens)
        if self.conv_branches is not None:
            x = tokens.reshape(batch * num_tokens, 1, patch)
            pooled = []
            for branch in self.conv_branches:
                feat = F.gelu(branch(x))
                pooled.append(feat.mean(dim=-1))
                pooled.append(feat.amax(dim=-1))
            conv_feat = torch.cat(pooled, dim=-1).reshape(
                batch, num_tokens, -1
            )
            hidden = hidden + self.conv_proj(conv_feat)
        if self.spec_proj is not None:
            # Compute rFFT in fp32 for stability under fp16 AMP.
            spec = torch.log1p(
                torch.fft.rfft(tokens.float(), dim=-1).abs()
            ).to(tokens.dtype)
            hidden = hidden + self.spec_proj(self.spec_norm(spec))
        return self.dropout(self.norm(hidden))
