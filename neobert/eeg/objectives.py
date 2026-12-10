"""Pretraining objective orchestration for the EEG backbone.

The trunk is intentionally duck-typed: it receives per-token patches
``(B, N, patch_len)``, per-token coordinates ``(B, N, 4)``, an optional
time-major token mask ``(B, N)`` and the ``grid=(T_w, C)`` layout, and returns a
sequence of hidden states (or an object with ``.hidden_states``) ordered by
depth.  The objective itself only owns heads and losses, so it can be tested
with a tiny dummy trunk before the real encoder lands.

Token order is time-major: ``n = t * C + c``.  ``mask=True`` means "masked"
(the online trunk must replace it with its mask token and exclude it from
attention); the EMA target always sees the full, unmasked input.

JEPA latent prediction is the default objective.  Input-space reconstruction
(CFM/MAE/quantile/FFT), contrastive and subject heads are opt-in diagnostics
with zero default weight; no discrete VQ tokenizer or LLM head is used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .ema import EMATarget
from .heads import (
    CFMHead,
    DiCTTransform,
    FFTMagnitudeHead,
    LatentPredictor,
    PatchDecoder,
    Pooler,
    ProjectionHead,
    QuantileDecoder,
    StimulusHead,
    SubjectAdversary,
    SummaryPredictor,
    dict_loss,
    make_patch_window,
    pinball_loss,
    sigreg_loss,
    stimulus_loss,
    vicreg_loss,
    weighted_reconstruction_loss,
)

__all__ = ["EEGBatch", "representation_diagnostics", "EEGPretrainObjective"]


@dataclass
class EEGBatch:
    """Tokenised batch consumed by :class:`EEGPretrainObjective`.

    ``patches``: ``(B, T_w, C, patch_len)`` standardised raw patches.
    ``coords``: ``(B, T_w, C, 4)`` with ``(x, y, z)`` in metres and ``t`` in
    seconds relative to the window centre.
    ``mask``: ``(B, T_w, C)`` or ``(B, T_w * C)`` boolean, ``True`` = masked.
    ``valid``: same shape, ``True`` = real token (padding is ``False``).
    ``stimulus``: ``(B, stimulus_dim)`` frozen extractor features for the
    window's time-locked stimulus, plus ``(B,)`` boolean ``stimulus_valid``.
    Windows from studies without a stimulus carry no row and are skipped.
    """

    patches: torch.Tensor
    coords: torch.Tensor
    mask: torch.Tensor
    valid: Optional[torch.Tensor] = None
    # Sparse reconstruction support (EEGPT mask_y).  When omitted, every
    # masked token is reconstructed.  It must be a subset of ``mask``.
    reconstruct_mask: Optional[torch.Tensor] = None
    patches2: Optional[torch.Tensor] = None
    coords2: Optional[torch.Tensor] = None
    subject_ids: Optional[torch.Tensor] = None
    stimulus: Optional[torch.Tensor] = None
    stimulus_valid: Optional[torch.Tensor] = None
    # Optional artifact-cleaned target view (EEG-X Denoising-JEPA): online
    # trunk sees noisy ``patches``, while EMA teacher & reconstruction heads
    # supervise against ``target_patches``.
    target_patches: Optional[torch.Tensor] = None


def _as_states(output) -> Tuple[torch.Tensor, ...]:
    if isinstance(output, torch.Tensor):
        raise TypeError(
            "trunk must return a sequence of hidden states, not a single tensor"
        )
    states = getattr(output, "hidden_states", output)
    return tuple(states)


@torch.no_grad()
def representation_diagnostics(
    online: torch.Tensor,
    target: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    max_tokens: int = 2048,
) -> Dict[str, torch.Tensor]:
    """Compute anti-collapse diagnostics for JEPA representations.

    Returns detached fp32 scalar tensors:
    - ``repr_std_mean`` / ``repr_std_min``: mean and minimum per-dimension
      standard deviation of online token representations.
    - ``repr_eff_rank``: Roy-Vetterli effective rank ``exp(H(sigma))`` of
      centred online representations (ranges in ``[1, D]`` for non-zero
      features; drops sharply under dimensional collapse).
    - ``online_target_cos``: mean cosine similarity between online and target
      representations on the selected tokens.
    """
    device = online.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    if valid is not None:
        mask = valid.to(device=device)
        if mask.shape != online.shape[:-1]:
            mask = mask.reshape(online.shape[:-1])
        x = online[mask].detach().float()
        y = target[mask].detach().float()
    else:
        x = online.detach().float().reshape(-1, online.shape[-1])
        y = target.detach().float().reshape(-1, target.shape[-1])

    n = x.shape[0]
    if n == 0:
        return {
            "repr_std_mean": zero,
            "repr_std_min": zero,
            "repr_eff_rank": zero,
            "online_target_cos": zero,
        }
    if max_tokens > 0 and n > max_tokens:
        stride = max(1, n // max_tokens)
        x = x[::stride]
        y = y[::stride]
        n = x.shape[0]

    cos = F.cosine_similarity(x, y, dim=-1).mean()
    if n < 2:
        return {
            "repr_std_mean": zero,
            "repr_std_min": zero,
            "repr_eff_rank": zero,
            "online_target_cos": cos,
        }

    with torch.autocast(device_type=device.type, enabled=False):
        std = x.std(dim=0, unbiased=False)
        centered = x - x.mean(dim=0, keepdim=True)
        if not bool(torch.isfinite(centered).all()):
            singular = None
        else:
            try:
                if centered.device.type == "mps":
                    # Move to CPU before casting to fp64, and cast back to fp32
                    # on CPU before moving to MPS (MPS rejects float64).
                    singular = (
                        torch.linalg.svdvals(centered.cpu().double())
                        .float()
                        .to(device)
                    )
                else:
                    singular = torch.linalg.svdvals(centered.float())
            except RuntimeError:
                singular = None
    if singular is not None:
        singular = singular.clamp_min(0.0)
        total = singular.sum()
    else:
        total = zero
    if singular is not None and float(total) > 1e-12:
        probs = singular / total
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
        eff_rank = entropy.exp()
    else:
        eff_rank = zero
    return {
        "repr_std_mean": std.mean(),
        "repr_std_min": std.min(),
        "repr_eff_rank": eff_rank,
        "online_target_cos": cos,
    }


class EEGPretrainObjective(nn.Module):
    """JEPA + optional CFM / MAE / contrastive / subject heads.

    Typical step::

        out = objective(batch, step=step, total_steps=total_steps)
        accelerator.backward(out["loss"])
        optimizer.step()
        scheduler.step()
        objective.update_ema(step=step, total_steps=total_steps)

    The EMA update must run after the optimizer step on every rank.  Under
    DeepSpeed ZeRO-2 call ``objective.target.update(params=<fp32 masters>)``
    instead of relying on the fp16 working parameters.
    """

    def __init__(
        self,
        trunk: nn.Module,
        hidden_size: int = 448,
        depths: Sequence[int] = (3, 7, 12),
        patch_len: int = 32,
        predictor_size: int = 256,
        num_subjects: int = 100,
        momentum: float = 0.999,
        final_momentum: float = 0.9999,
        # JEPA is the main objective.  Input-space reconstruction heads are
        # diagnostics/ablations only and default to zero weight.
        use_cfm: bool = False,
        use_decoder: bool = False,
        use_contrastive: bool = False,
        use_subject: bool = False,
        jepa_weight: float = 1.0,
        vicreg_weight: float = 0.05,
        cfm_weight: float = 0.0,
        mae_weight: float = 0.0,
        contrastive_weight: float = 0.1,
        subject_weight: float = 0.02,
        cfm_warmup_steps: int = 0,
        temperature: float = 0.2,
        # Overlap-aware patch loss (granite PatchTST-FM, modeling_patchtst_fm.py:219-245).
        patch_loss_windowing: str = "triangular",
        # Target-view augmentation (brain2qwerty_v2/augmentations.py:15-90).
        target_offset_sd: float = 0.0,
        target_noise_sd: float = 0.0,
        # Visible-token auxiliary loss (LaBraM symmetric loss,
        # engine_for_pretraining.py:100-118; TSPulse mask_and_full).
        visible_weight: float = 0.0,
        # Content-aware loss (BrainBERT, criterions/pretrain_masked_criterion.py:20-35).
        content_aware_alpha: float = 0.0,
        content_threshold: float = 1.0,
        # Staged losses (brain2qwerty_v2/config/xp_config.py:72-80).
        jepa_start_step: int = 0,
        cfm_start_step: int = 0,
        mae_start_step: int = 0,
        contrastive_start_step: int = 0,
        subject_start_step: int = 0,
        quantile_start_step: int = 0,
        fft_start_step: int = 0,
        renormalize_active: bool = False,
        # Quantile decoder (granite PatchTST-FM) and FFT magnitude head
        # (LaBraM / BrainBERT / TSPulse spectral target).
        use_quantile: bool = False,
        num_quantiles: int = 5,
        quantile_weight: float = 0.1,
        use_fft: bool = False,
        fft_weight: float = 0.1,
        # EEGPT predictor -> reconstructor skip (pretrain/engine_pretraining.py:
        # 132-138: comb_z is context summaries + predicted target summaries).
        # Only relevant when a reconstruction head is explicitly enabled.
        decoder_conditioning: str = "encoder",
        # Stimulus prediction: align the window latent with frozen text/speech/
        # image/video extractor features.  This is the only objective that ties
        # the representation to semantics rather than to waveform statistics.
        # Requires cached target features, so it defaults to off.
        stimulus_weight: float = 0.0,
        stimulus_dim: int = 5120,
        stimulus_intermediate_size: Optional[int] = None,
        stimulus_loss_type: str = "cosine",
        stimulus_start_step: int = 0,
        # EEGPT-style full-sequence summary alignment
        # (pretrain/modeling_pretraining.py:518-658): a small temporal
        # transformer predicts per-time-window summaries for every window.
        summary_weight: float = 0.0,
        summary_depth: int = 2,
        summary_heads: int = 8,
        summary_intermediate_size: Optional[int] = None,
        summary_start_step: int = 0,
        # EEG-DINO-style channel-subset views for the summary predictor.
        # Each extra view runs the online trunk once and predicts the full
        # EMA teacher summary; 0 disables the extra views.
        summary_views: int = 0,
        summary_view_keep: float = 0.7,
        # EEGPT uses MSE; smooth-L1 is the previous default.
        jepa_loss_type: str = "smooth_l1",
        # EEGPT ramps EMA 0.996 -> 1.0 linearly; cosine is the previous default.
        momentum_schedule: str = "cosine",
        # "ema" is the default JEPA target; "frozen" keeps the initial copy
        # (pEEG-style frozen-teacher ablation).
        teacher_mode: str = "ema",
        # Online-only corruption for Denoising-JEPA when paired clean shards
        # are not precomputed: corrupts online input while EMA teacher sees
        # clean patches (disabled in eval and by default).
        online_offset_sd: float = 0.0,
        online_noise_sd: float = 0.0,
        # Temporally Centered SIGReg (LeJEPA / LeWM Epps-Pulley anti-collapse).
        sigreg_weight: float = 0.0,
        sigreg_temporally_centered: bool = True,
        sigreg_num_slices: int = 64,
        sigreg_num_knots: int = 17,
        sigreg_t_max: float = 3.0,
        sigreg_start_step: int = 0,
        # EEG-X DiCT parameter-free feature-space reconstruction head.
        use_dict: bool = False,
        dict_weight: float = 0.0,
        dict_start_step: int = 0,
        dict_num_groups: int = 8,
        dict_kernels_per_group: int = 8,
        dict_kernel_size: int = 9,
        dict_dilations: Sequence[int] = (1, 2, 4),
        # Compute detached anti-collapse diagnostics (std, effective rank, cos).
        compute_diagnostics: bool = True,
    ):
        super().__init__()
        if not depths:
            raise ValueError("depths must contain at least one layer index")
        depths = tuple(int(d) for d in depths)
        if list(depths) != sorted(set(depths)):
            raise ValueError("depths must be strictly increasing")
        if cfm_warmup_steps < 0:
            raise ValueError("cfm_warmup_steps must be >= 0")
        if decoder_conditioning not in ("encoder", "predictor", "both"):
            raise ValueError(
                "decoder_conditioning must be 'encoder', 'predictor' or 'both'"
            )
        if jepa_loss_type not in ("smooth_l1", "mse"):
            raise ValueError("jepa_loss_type must be 'smooth_l1' or 'mse'")
        if momentum_schedule not in ("cosine", "linear"):
            raise ValueError("momentum_schedule must be 'cosine' or 'linear'")
        if teacher_mode not in ("ema", "frozen"):
            raise ValueError("teacher_mode must be 'ema' or 'frozen'")
        if summary_views < 0:
            raise ValueError("summary_views must be >= 0")
        if not 0.0 < summary_view_keep <= 1.0:
            raise ValueError("summary_view_keep must be in (0, 1]")
        if summary_views > 0 and summary_weight <= 0:
            raise ValueError("summary_views requires summary_weight > 0")
        if summary_weight > 0:
            if summary_depth < 1:
                raise ValueError("summary_depth must be >= 1")
            if summary_heads < 1:
                raise ValueError("summary_heads must be >= 1")
            if hidden_size % summary_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by summary_heads"
                )
        for start in (
            jepa_start_step,
            cfm_start_step,
            mae_start_step,
            contrastive_start_step,
            subject_start_step,
            quantile_start_step,
            fft_start_step,
            summary_start_step,
            sigreg_start_step,
            dict_start_step,
        ):
            if start < 0:
                raise ValueError("loss start steps must be >= 0")
        for name, value in {
            "jepa_weight": jepa_weight,
            "vicreg_weight": vicreg_weight,
            "sigreg_weight": sigreg_weight,
            "dict_weight": dict_weight,
            "cfm_weight": cfm_weight,
            "mae_weight": mae_weight,
            "contrastive_weight": contrastive_weight,
            "subject_weight": subject_weight,
            "visible_weight": visible_weight,
            "content_aware_alpha": content_aware_alpha,
            "quantile_weight": quantile_weight,
            "fft_weight": fft_weight,
            "summary_weight": summary_weight,
        }.items():
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if num_quantiles < 2:
            raise ValueError("num_quantiles must be >= 2")

        self.trunk = trunk
        self.target = EMATarget(
            trunk,
            momentum=momentum,
            final_momentum=final_momentum,
            schedule=momentum_schedule,
        )

        self.hidden_size = int(hidden_size)
        self.depths = depths
        self.patch_len = int(patch_len)
        self.temperature = float(temperature)
        self.cfm_warmup_steps = int(cfm_warmup_steps)
        self.patch_loss_windowing = str(patch_loss_windowing)
        self.target_offset_sd = float(target_offset_sd)
        self.target_noise_sd = float(target_noise_sd)
        self.online_offset_sd = float(online_offset_sd)
        self.online_noise_sd = float(online_noise_sd)
        self.sigreg_weight = float(sigreg_weight)
        self.sigreg_temporally_centered = bool(sigreg_temporally_centered)
        self.sigreg_num_slices = int(sigreg_num_slices)
        self.sigreg_num_knots = int(sigreg_num_knots)
        self.sigreg_t_max = float(sigreg_t_max)
        self.sigreg_start_step = int(sigreg_start_step)
        self.dict_weight = float(dict_weight)
        self.dict_start_step = int(dict_start_step)
        self.visible_weight = float(visible_weight)
        self.content_aware_alpha = float(content_aware_alpha)
        self.content_threshold = float(content_threshold)
        self.jepa_start_step = int(jepa_start_step)
        self.cfm_start_step = int(cfm_start_step)
        self.mae_start_step = int(mae_start_step)
        self.contrastive_start_step = int(contrastive_start_step)
        self.subject_start_step = int(subject_start_step)
        self.quantile_start_step = int(quantile_start_step)
        self.fft_start_step = int(fft_start_step)
        self.renormalize_active = bool(renormalize_active)
        self.quantile_weight = float(quantile_weight)
        self.fft_weight = float(fft_weight)
        self.decoder_conditioning = str(decoder_conditioning)
        self.summary_weight = float(summary_weight)
        self.summary_start_step = int(summary_start_step)
        self.summary_views = int(summary_views)
        self.summary_view_keep = float(summary_view_keep)
        self.jepa_loss_type = str(jepa_loss_type)
        self.teacher_mode = str(teacher_mode)
        self.compute_diagnostics = bool(compute_diagnostics)

        self.jepa_weight = float(jepa_weight)
        self.vicreg_weight = float(vicreg_weight)
        self.cfm_weight = float(cfm_weight)
        self.mae_weight = float(mae_weight)
        self.contrastive_weight = float(contrastive_weight)
        self.subject_weight = float(subject_weight)
        self.register_buffer(
            "patch_weight", make_patch_window(patch_len, patch_loss_windowing)
        )
        self.register_buffer(
            "quantiles",
            torch.linspace(0.05, 0.95, int(num_quantiles)),
        )

        self.predictors = nn.ModuleList(
            LatentPredictor(hidden_size, predictor_size) for _ in depths
        )
        trunk_cfg = getattr(trunk, "config", None)
        rope_min_wl = float(getattr(trunk_cfg, "rope_min_wavelength", 0.125))
        rope_max_wl = float(getattr(trunk_cfg, "rope_max_wavelength", 8.0))
        self.cfm = (
            CFMHead(
                hidden_size=hidden_size,
                patch_len=patch_len,
                min_wavelength=rope_min_wl,
                max_wavelength=rope_max_wl,
            )
            if use_cfm
            else None
        )
        self._use_decoder = bool(use_decoder)
        self.decoder = (
            PatchDecoder(hidden_size=hidden_size, patch_len=patch_len)
            if (use_decoder or use_dict)
            else None
        )
        self.dict_transform = (
            DiCTTransform(
                num_groups=dict_num_groups,
                kernels_per_group=dict_kernels_per_group,
                kernel_size=dict_kernel_size,
                dilations=dict_dilations,
            )
            if use_dict
            else None
        )

        self.pooler = (
            Pooler(hidden_size) if (use_contrastive or use_subject) else None
        )
        if use_contrastive:
            self.projection = ProjectionHead(hidden_size)
            self.ema_projection = copy.deepcopy(self.projection)
            for parameter in self.ema_projection.parameters():
                parameter.requires_grad_(False)
            self.ema_projection.eval()
        else:
            self.projection = None
            self.ema_projection = None

        self.subject = (
            SubjectAdversary(hidden_size, num_subjects) if use_subject else None
        )
        self.quantile_decoder = (
            QuantileDecoder(
                hidden_size=hidden_size,
                patch_len=patch_len,
                num_quantiles=num_quantiles,
            )
            if use_quantile
            else None
        )
        self.fft_head = (
            FFTMagnitudeHead(hidden_size=hidden_size, patch_len=patch_len)
            if use_fft
            else None
        )
        # EEGPT's reconstructor consumes comb_z (context encoder summaries +
        # predicted target summaries).  ``both`` learns a small fusion of the
        # encoder tap and the last JEPA predictor; ``predictor`` uses the
        # predictor alone; ``encoder`` preserves the pre-EEGPT behaviour.
        reconstructs = any(
            head is not None
            for head in (self.cfm, self.decoder, self.quantile_decoder, self.fft_head)
        )
        self.recon_fusion = (
            nn.Linear(2 * hidden_size, hidden_size)
            if reconstructs and self.decoder_conditioning == "both"
            else None
        )

        if stimulus_weight < 0.0:
            raise ValueError("stimulus_weight must be >= 0")
        if stimulus_loss_type not in ("cosine", "smooth_l1"):
            raise ValueError("stimulus_loss_type must be 'cosine' or 'smooth_l1'")
        self.stimulus_weight = float(stimulus_weight)
        self.stimulus_start_step = int(stimulus_start_step)
        self.stimulus_loss_type = str(stimulus_loss_type)
        self.stimulus = (
            StimulusHead(
                hidden_size=hidden_size,
                stimulus_dim=stimulus_dim,
                intermediate_size=stimulus_intermediate_size,
            )
            if stimulus_weight > 0
            else None
        )

        if summary_weight > 0:
            intermediate = (
                int(summary_intermediate_size)
                if summary_intermediate_size is not None
                else 2 * hidden_size
            )
            if intermediate < 1:
                raise ValueError(
                    "summary_intermediate_size must be positive"
                )
            self.summary = SummaryPredictor(
                hidden_size=hidden_size,
                num_heads=summary_heads,
                intermediate_size=intermediate,
                depth=summary_depth,
                dropout=0.0,
                min_wavelength=rope_min_wl,
                max_wavelength=rope_max_wl,
            )
        else:
            self.summary = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.target.eval()
        if self.ema_projection is not None:
            self.ema_projection.eval()
        return self

    def _apply(self, fn, recurse: bool = True):
        # Move ema_projection without truncating fp32 mantissa bits through
        # fp16/bf16 when DeepSpeed calls module.half() / module.bfloat16().
        ema_proj = self._modules.pop("ema_projection", None)
        try:
            super()._apply(fn, recurse=recurse)
            if ema_proj is not None:
                def _keep_fp32(tensor: torch.Tensor) -> torch.Tensor:
                    if tensor.is_floating_point():
                        probe = fn(
                            torch.empty(
                                0, device=tensor.device, dtype=torch.float32
                            )
                        )
                        if isinstance(probe, torch.Tensor):
                            return tensor.to(
                                device=probe.device, dtype=torch.float32
                            )
                        return tensor.float()
                    return fn(tensor)

                ema_proj._apply(_keep_fp32, recurse=recurse)
        finally:
            if ema_proj is not None:
                self._modules["ema_projection"] = ema_proj
        return self

    @staticmethod
    def _gate(weight: float, start: int, step: int, warmup: int = 0) -> float:
        if step < start:
            return 0.0
        if warmup > 0:
            return weight * min(1.0, float(step - start) / float(warmup))
        return weight

    def effective_weights(self, step: int = 0) -> Dict[str, float]:
        """Staged loss weights (brain2qwerty_v2/config/xp_config.py:72-80).

        Each auxiliary loss is gated by its start step; CFM keeps its optional
        linear warmup.  With ``renormalize_active=True`` the active weights are
        rescaled to the sum of the configured weights, so turning a head on
        does not change the overall loss scale.
        """
        # A head that was not instantiated gets zero weight, so staged
        # renormalisation never counts disabled heads.
        base = {
            "jepa": self.jepa_weight,
            "vicreg": self.vicreg_weight,
            "sigreg": self.sigreg_weight,
            "visible": self.visible_weight,
            "cfm": self.cfm_weight if self.cfm is not None else 0.0,
            "mae": self.mae_weight if self.decoder is not None else 0.0,
            "dict": (
                self.dict_weight if self.dict_transform is not None else 0.0
            ),
            "contrastive": (
                self.contrastive_weight if self.projection is not None else 0.0
            ),
            "subject": self.subject_weight if self.subject is not None else 0.0,
            "quantile": (
                self.quantile_weight if self.quantile_decoder is not None else 0.0
            ),
            "fft": self.fft_weight if self.fft_head is not None else 0.0,
            "summary": self.summary_weight if self.summary is not None else 0.0,
            "stimulus": (
                self.stimulus_weight if self.stimulus is not None else 0.0
            ),
        }
        weights = {
            "jepa": self._gate(base["jepa"], self.jepa_start_step, step),
            "vicreg": self._gate(
                base["vicreg"], self.jepa_start_step, step
            ),
            "sigreg": self._gate(
                base["sigreg"], self.sigreg_start_step, step
            ),
            "visible": self._gate(
                base["visible"], self.jepa_start_step, step
            ),
            "cfm": self._gate(
                base["cfm"],
                self.cfm_start_step,
                step,
                self.cfm_warmup_steps,
            ),
            "mae": self._gate(base["mae"], self.mae_start_step, step),
            "dict": self._gate(base["dict"], self.dict_start_step, step),
            "contrastive": self._gate(
                base["contrastive"], self.contrastive_start_step, step
            ),
            "subject": self._gate(
                base["subject"], self.subject_start_step, step
            ),
            "quantile": self._gate(
                base["quantile"], self.quantile_start_step, step
            ),
            "fft": self._gate(base["fft"], self.fft_start_step, step),
            "summary": self._gate(
                base["summary"], self.summary_start_step, step
            ),
            "stimulus": self._gate(
                base["stimulus"], self.stimulus_start_step, step
            ),
        }
        if self.renormalize_active:
            configured = sum(base.values())
            active = sum(weights.values())
            if active > 0:
                scale = configured / active
                weights = {key: value * scale for key, value in weights.items()}
        return weights

    @torch.no_grad()
    def update_ema(
        self,
        online: Optional[nn.Module] = None,
        params: Optional[list] = None,
        projection_params: Optional[list] = None,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> float:
        """Update the target trunk (and EMA projection) after an optimizer step.

        Pass ``params`` (and ``projection_params`` when contrastive is enabled)
        under DeepSpeed ZeRO-2, where the module exposes fp16/bf16 working
        copies rather than fp32 master weights.
        """
        if self.teacher_mode == "frozen":
            return 1.0
        if online is None and params is None:
            online = self.trunk
        momentum = self.target.update(
            online, params=params, step=step, total_steps=total_steps
        )
        if self.projection is not None:
            proj_sources = (
                projection_params
                if projection_params is not None
                else list(self.projection.parameters())
            )
            for source, target in zip(
                proj_sources, self.ema_projection.parameters()
            ):
                target.mul_(momentum).add_(
                    source.detach().to(device=target.device, dtype=torch.float32),
                    alpha=1.0 - momentum,
                )
        return momentum

    def _apply_view_noise(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
        offset_sd: float,
        noise_sd: float,
    ) -> torch.Tensor:
        if not self.training or (offset_sd <= 0 and noise_sd <= 0):
            return tokens
        batch, num_tokens, patch = tokens.shape
        times, channels = grid
        x = tokens.reshape(batch, times, channels, patch)
        v = valid.reshape(batch, times, channels, 1).to(x.dtype)
        if offset_sd > 0:
            offset = (
                torch.randn(batch, 1, channels, 1, device=x.device, dtype=x.dtype)
                * offset_sd
            )
            x = x + offset * v
        if noise_sd > 0:
            x = x + torch.randn_like(x) * noise_sd * v
        return x.reshape(batch, num_tokens, patch)

    def _augment_online(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
    ) -> torch.Tensor:
        """Online-only noise injection for asymmetric Denoising-JEPA."""
        return self._apply_view_noise(
            tokens, valid, grid, self.online_offset_sd, self.online_noise_sd
        )

    def _augment_target(
        self,
        tokens: torch.Tensor,
        valid: torch.Tensor,
        grid: Tuple[int, int],
    ) -> torch.Tensor:
        """Mild target-view augmentation (brain2qwerty augmentations.py:15-90)."""
        return self._apply_view_noise(
            tokens, valid, grid, self.target_offset_sd, self.target_noise_sd
        )

    def _check_taps(
        self, states: Tuple[torch.Tensor, ...], batch: int, tokens: int, name: str
    ) -> None:
        if len(states) <= self.depths[-1]:
            raise ValueError(
                f"{name} returned {len(states)} hidden states, but depth "
                f"{self.depths[-1]} was requested"
            )
        expected = (batch, tokens, self.hidden_size)
        for depth in self.depths:
            if tuple(states[depth].shape) != expected:
                raise ValueError(
                    f"{name} state {depth} has shape "
                    f"{tuple(states[depth].shape)}, expected {expected}"
                )

    def _jepa_loss(self, prediction: torch.Tensor, target: torch.Tensor):
        if self.jepa_loss_type == "mse":
            return F.mse_loss(prediction.float(), target)
        return F.smooth_l1_loss(prediction.float(), target)

    def _reconstruct_features(
        self, online_last: torch.Tensor, reconstruct_mask: torch.Tensor
    ) -> torch.Tensor:
        """Build the EEGPT ``comb_z`` equivalent for reconstruction heads."""
        # Cast before boolean indexing: MPS does not implement the backward of
        # half-precision index operations (torch 2.5).
        online_float = online_last.float()
        encoded = online_float[reconstruct_mask]
        if self.decoder_conditioning == "encoder":
            return encoded
        predicted = self.predictors[-1](online_float, reconstruct_mask)
        if self.decoder_conditioning == "predictor":
            return predicted
        if self.recon_fusion is None:
            raise RuntimeError(
                "decoder_conditioning='both' requires a reconstruction head"
            )
        return self.recon_fusion(torch.cat((encoded, predicted), dim=-1))

    def forward(
        self,
        batch: EEGBatch,
        step: int = 0,
        total_steps: Optional[int] = None,
        subject_alpha: float = 0.0,
        compute_diagnostics: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        patches = batch.patches
        if patches.dim() != 4:
            raise ValueError(
                "patches must be (batch, time_windows, channels, patch_len)"
            )
        batch_size, num_times, channels, patch_len = patches.shape
        num_tokens = num_times * channels
        if patch_len != self.patch_len:
            raise ValueError(
                f"patch_len={patch_len} does not match head config "
                f"{self.patch_len}"
            )
        if tuple(batch.coords.shape) != (batch_size, num_times, channels, 4):
            raise ValueError("coords must be (batch, time_windows, channels, 4)")

        mask = batch.mask
        if mask.dtype != torch.bool:
            raise TypeError("mask must be a boolean tensor")
        if mask.shape == (batch_size, num_times, channels):
            mask = mask.reshape(batch_size, num_tokens)
        elif mask.shape != (batch_size, num_tokens):
            raise ValueError(
                "mask must be (batch, time_windows, channels) or "
                "(batch, time_windows * channels)"
            )

        tokens = patches.reshape(batch_size, num_tokens, patch_len)
        coords = batch.coords.reshape(batch_size, num_tokens, 4)
        grid = (num_times, channels)

        if batch.valid is None:
            valid = torch.ones(
                batch_size, num_tokens, dtype=torch.bool, device=tokens.device
            )
        else:
            valid = batch.valid
            if valid.dtype != torch.bool:
                raise TypeError("valid must be a boolean tensor")
            valid = valid.to(device=tokens.device)
            if valid.shape == (batch_size, num_times, channels):
                valid = valid.reshape(batch_size, num_tokens)
            elif valid.shape != (batch_size, num_tokens):
                raise ValueError(
                    "valid must be (batch, time_windows, channels) or "
                    "(batch, time_windows * channels)"
                )
        loss_mask = mask & valid

        if batch.reconstruct_mask is None:
            reconstruct_mask = loss_mask
        else:
            reconstruct_mask = batch.reconstruct_mask
            if reconstruct_mask.dtype != torch.bool:
                raise TypeError("reconstruct_mask must be a boolean tensor")
            reconstruct_mask = reconstruct_mask.to(device=tokens.device)
            if reconstruct_mask.shape == (batch_size, num_times, channels):
                reconstruct_mask = reconstruct_mask.reshape(
                    batch_size, num_tokens
                )
            elif reconstruct_mask.shape != (batch_size, num_tokens):
                raise ValueError(
                    "reconstruct_mask must be (batch, time_windows, channels) "
                    "or (batch, time_windows * channels)"
                )
            # The sparse reconstruction target is always a subset of the
            # representation target and of the real tokens.
            reconstruct_mask = reconstruct_mask & loss_mask
        has_reconstruct = bool(reconstruct_mask.any())

        if batch.target_patches is not None:
            if batch.target_patches.shape != patches.shape:
                raise ValueError("target_patches must match patches")
            target_raw_tokens = (
                batch.target_patches.to(device=tokens.device, dtype=tokens.dtype)
                .reshape(batch_size, num_tokens, patch_len)
            )
        else:
            target_raw_tokens = tokens

        online_tokens = self._augment_online(tokens, valid, grid)
        online_states = _as_states(
            self.trunk(
                online_tokens, coords=coords, mask=mask, valid=valid, grid=grid
            )
        )
        with torch.no_grad(), torch.autocast(
            device_type=tokens.device.type, enabled=False
        ):
            target_tokens = self._augment_target(
                target_raw_tokens.float(), valid, grid
            )
            target_states = _as_states(
                self.target(
                    target_tokens,
                    coords=coords.float(),
                    mask=None,
                    valid=valid,
                    grid=grid,
                )
            )

        self._check_taps(online_states, batch_size, num_tokens, "online trunk")
        self._check_taps(target_states, batch_size, num_tokens, "EMA trunk")

        online_taps = tuple(online_states[d] for d in self.depths)
        target_taps = tuple(target_states[d] for d in self.depths)

        # Keep the zero on the graph so an all-visible batch still supports
        # backward() instead of raising "does not require grad".
        zero = next(self.predictors.parameters()).float().sum() * 0.0
        has_mask = bool(loss_mask.any())

        jepa_loss = zero
        visible_loss = zero
        vicreg = zero
        predictions_by_depth = [[] for _ in self.predictors]
        if has_mask:
            for index, (predictor, online_tap, target_tap) in enumerate(
                zip(self.predictors, online_taps, target_taps)
            ):
                prediction = predictor(online_tap.float(), loss_mask)
                target = F.layer_norm(
                    target_tap[loss_mask].float(), (self.hidden_size,)
                )
                jepa_loss = jepa_loss + self._jepa_loss(
                    prediction, target.detach()
                )
                predictions_by_depth[index].append(prediction)
            jepa_loss = jepa_loss / len(self.predictors)

        # Visible-token auxiliary loss: LaBraM's symmetric masked/unmasked
        # objective (engine_for_pretraining.py:100-118) and TSPulse
        # mask_and_full.
        visible = valid & ~loss_mask
        if self.visible_weight > 0 and bool(visible.any()):
            for index, (predictor, online_tap, target_tap) in enumerate(
                zip(self.predictors, online_taps, target_taps)
            ):
                prediction = predictor(online_tap.float(), visible)
                target = F.layer_norm(
                    target_tap[visible].float(), (self.hidden_size,)
                )
                visible_loss = visible_loss + self._jepa_loss(
                    prediction, target.detach()
                )
                predictions_by_depth[index].append(prediction)
            visible_loss = visible_loss / len(self.predictors)

        if self.vicreg_weight > 0 and any(predictions_by_depth):
            terms = [
                vicreg_loss(torch.cat(predictions, dim=0))["loss"]
                for predictions in predictions_by_depth
                if predictions
            ]
            if terms:
                vicreg = sum(terms) / len(terms)

        sigreg = zero
        if self.sigreg_weight > 0 and bool(valid.any()):
            sigreg = sigreg_loss(
                online_taps[-1].reshape(
                    batch_size, num_times, channels, self.hidden_size
                ),
                valid=valid.reshape(batch_size, num_times, channels),
                temporally_centered=self.sigreg_temporally_centered,
                num_slices=self.sigreg_num_slices,
                num_knots=self.sigreg_num_knots,
                t_max=self.sigreg_t_max,
            )

        # EEGPT full-sequence summary alignment: pool the visible channels in
        # every window, replace fully-targeted windows with a learned mask
        # token, and predict summaries for all time windows (not only masked
        # tokens).  This is the summary-level counterpart of the token JEPA.
        summary_loss = zero
        summary_view_loss = zero
        if self.summary is not None:
            online_last = online_taps[-1]
            target_last = target_taps[-1]
            online4 = online_last.reshape(
                batch_size, num_times, channels, self.hidden_size
            )
            target4 = target_last.reshape(
                batch_size, num_times, channels, self.hidden_size
            )
            valid4 = valid.reshape(batch_size, num_times, channels)
            loss4 = loss_mask.reshape(batch_size, num_times, channels)
            context4 = valid4 & ~loss4
            context_count = context4.sum(dim=-1)
            target_count = valid4.sum(dim=-1)
            window_valid = target_count > 0

            online_summary = (
                online4 * context4.unsqueeze(-1).to(online4.dtype)
            ).sum(dim=2) / context_count.clamp_min(1).unsqueeze(-1).to(
                online4.dtype
            )
            target_summary = (
                target4 * valid4.unsqueeze(-1).to(target4.dtype)
            ).sum(dim=2) / target_count.clamp_min(1).unsqueeze(-1).to(
                target4.dtype
            )
            coords4 = coords.reshape(batch_size, num_times, channels, 4)
            summary_coords = torch.zeros(
                batch_size,
                num_times,
                4,
                device=coords.device,
                dtype=coords.dtype,
            )
            summary_coords[..., 3] = (
                coords4[..., 3] * valid4.to(coords4.dtype)
            ).sum(dim=2) / target_count.clamp_min(1).to(coords4.dtype)
            window_target = context_count == 0
            prediction = self.summary(
                online_summary.float(), summary_coords, window_target
            )
            target_normalized = F.layer_norm(
                target_summary.float(), (self.hidden_size,)
            )
            if bool(window_valid.any()):
                summary_loss = self._jepa_loss(
                    prediction[window_valid],
                    target_normalized[window_valid].detach(),
                )

            # Channel-subset views: the student sees only a subset of
            # electrodes, while the teacher target remains the full input.
            # This is a lightweight 2+-view version of EEG-DINO's channel-
            # aware self-distillation (MICCAI 2025, Sec. 2.1).
            if self.summary_views > 0:
                view_losses = []
                keep_count = max(
                    1,
                    min(
                        channels,
                        int(round(self.summary_view_keep * channels)),
                    ),
                )
                for _ in range(self.summary_views):
                    scores = torch.rand(
                        batch_size,
                        channels,
                        device=tokens.device,
                    )
                    keep_indices = scores.topk(keep_count, dim=1).indices
                    keep = torch.zeros(
                        batch_size,
                        channels,
                        dtype=torch.bool,
                        device=tokens.device,
                    )
                    keep.scatter_(1, keep_indices, True)
                    view_valid4 = valid4 & keep[:, None, :]
                    view_valid = view_valid4.reshape(batch_size, num_tokens)
                    if not bool(view_valid.any()):
                        continue
                    view_states = _as_states(
                        self.trunk(
                            tokens,
                            coords=coords,
                            mask=mask,
                            valid=view_valid,
                            grid=grid,
                        )
                    )
                    self._check_taps(
                        view_states,
                        batch_size,
                        num_tokens,
                        "online trunk view",
                    )
                    view_last = view_states[self.depths[-1]].reshape(
                        batch_size,
                        num_times,
                        channels,
                        self.hidden_size,
                    )
                    view_context4 = view_valid4 & ~loss4
                    view_context_count = view_context4.sum(dim=-1)
                    view_window_valid = view_valid4.any(dim=-1)
                    view_summary = (
                        view_last
                        * view_context4.unsqueeze(-1).to(view_last.dtype)
                    ).sum(dim=2) / view_context_count.clamp_min(
                        1
                    ).unsqueeze(-1).to(view_last.dtype)
                    view_target = view_context_count == 0
                    view_prediction = self.summary(
                        view_summary.float(), summary_coords, view_target
                    )
                    view_loss_mask = view_window_valid & window_valid
                    if bool(view_loss_mask.any()):
                        view_losses.append(
                            self._jepa_loss(
                                view_prediction[view_loss_mask],
                                target_normalized[view_loss_mask].detach(),
                            )
                        )
                if view_losses:
                    summary_view_loss = sum(view_losses) / len(view_losses)
                    summary_loss = 0.5 * (
                        summary_loss + summary_view_loss
                    )

        stimulus_loss_value = zero
        if self.stimulus is not None and batch.stimulus is not None:
            last = online_taps[-1].float()
            token_weights = valid.to(last.dtype).unsqueeze(-1)
            pooled = (last * token_weights).sum(dim=1) / token_weights.sum(
                dim=1
            ).clamp_min(1.0)
            target_features = batch.stimulus.to(pooled.device).float()
            if target_features.shape[0] != batch_size:
                raise ValueError(
                    "stimulus must be (batch, stimulus_dim), got "
                    f"{tuple(target_features.shape)} for batch={batch_size}"
                )
            if target_features.shape[1] != self.stimulus.stimulus_dim:
                raise ValueError(
                    f"stimulus width {target_features.shape[1]} does not match "
                    f"stimulus_dim={self.stimulus.stimulus_dim}"
                )
            row_valid = (
                torch.ones(batch_size, dtype=torch.bool, device=pooled.device)
                if batch.stimulus_valid is None
                else batch.stimulus_valid.to(pooled.device).bool()
            )
            if bool(row_valid.any()):
                stimulus_loss_value = stimulus_loss_value + stimulus_loss(
                    self.stimulus(pooled[row_valid]),
                    target_features[row_valid],
                    self.stimulus_loss_type,
                )

        cfm_loss = zero
        if self.cfm is not None and has_reconstruct:
            hidden_masked = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            coords_masked = coords[reconstruct_mask].float()
            target_patch = target_raw_tokens[reconstruct_mask].float()
            source = torch.randn_like(target_patch)
            flow = torch.rand(
                target_patch.shape[0], 1, device=target_patch.device
            )
            interpolated = (1.0 - flow) * source + flow * target_patch
            velocity = self.cfm(
                hidden_masked, coords_masked, interpolated, flow.squeeze(-1)
            )
            error = (velocity.float() - (target_patch - source)).pow(2)
            cfm_loss = weighted_reconstruction_loss(
                error,
                target_patch,
                self.patch_weight,
                self.content_aware_alpha,
                self.content_threshold,
            )

        mae_loss = zero
        dict_loss_value = zero
        if self.decoder is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            prediction = self.decoder(hidden_reconstruct)
            target_patch = target_raw_tokens[reconstruct_mask].float()
            if self._use_decoder or self.mae_weight > 0:
                error = F.smooth_l1_loss(
                    prediction.float(), target_patch, reduction="none"
                )
                mae_loss = weighted_reconstruction_loss(
                    error,
                    target_patch,
                    self.patch_weight,
                    self.content_aware_alpha,
                    self.content_threshold,
                )
            if self.dict_transform is not None:
                dict_loss_value = dict_loss(
                    prediction, target_patch, self.dict_transform
                )

        quantile_loss_value = zero
        if self.quantile_decoder is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            target_patch = target_raw_tokens[reconstruct_mask].float()
            prediction = self.quantile_decoder(hidden_reconstruct)
            error = pinball_loss(
                prediction, target_patch, self.quantiles, reduction="none"
            )
            quantile_loss_value = weighted_reconstruction_loss(
                error,
                target_patch,
                self.patch_weight,
                self.content_aware_alpha,
                self.content_threshold,
            )

        fft_loss_value = zero
        if self.fft_head is not None and has_reconstruct:
            hidden_reconstruct = self._reconstruct_features(
                online_taps[-1], reconstruct_mask
            )
            target_patch = target_raw_tokens[reconstruct_mask].float()
            prediction = self.fft_head(hidden_reconstruct)
            magnitude = torch.log1p(
                torch.fft.rfft(
                    target_patch, n=self.fft_head.n_fft, dim=-1
                ).abs()
            )
            fft_loss_value = F.mse_loss(prediction.float(), magnitude)

        contrastive_loss = zero
        if self.projection is not None and batch.patches2 is not None:
            if batch.patches2.shape != patches.shape:
                raise ValueError("patches2 must match patches")
            coords2 = batch.coords2 if batch.coords2 is not None else batch.coords
            if coords2.shape != batch.coords.shape:
                raise ValueError("coords2 must match coords")
            tokens2 = batch.patches2.reshape(
                batch_size, num_tokens, patch_len
            )
            coords2 = coords2.reshape(batch_size, num_tokens, 4)
            with torch.no_grad(), torch.autocast(
                device_type=tokens.device.type, enabled=False
            ):
                target_tokens2 = self._augment_target(
                    tokens2.float(), valid, grid
                )
                target_states2 = _as_states(
                    self.target(
                        target_tokens2,
                        coords=coords2.float(),
                        mask=None,
                        valid=valid,
                        grid=grid,
                    )
                )
                self._check_taps(
                    target_states2, batch_size, num_tokens, "EMA trunk view 2"
                )
                target_last = target_states2[self.depths[-1]]
                key = self.pooler(target_last.float(), valid).float()
                key = F.normalize(self.ema_projection(key), dim=-1)

            query = self.pooler(online_taps[-1].float(), valid & ~mask)
            query = F.normalize(self.projection(query), dim=-1)
            logits = query @ key.t() / self.temperature
            if batch_size > 1:
                labels = torch.arange(batch_size, device=logits.device)
                contrastive_loss = F.cross_entropy(logits.float(), labels)
            else:
                contrastive_loss = 1.0 - (query * key).sum(dim=-1).mean()

        subject_loss = zero
        if self.subject is not None and batch.subject_ids is not None:
            pooled = self.pooler(online_taps[-1].float(), valid & ~mask)
            logits = self.subject(pooled, alpha=float(subject_alpha))
            subject_loss = F.cross_entropy(
                logits.float(), batch.subject_ids.to(logits.device).long()
            )

        weights = self.effective_weights(step)
        total = (
            weights["jepa"] * jepa_loss
            + weights["vicreg"] * vicreg
            + weights["sigreg"] * sigreg
            + weights["visible"] * visible_loss
            + weights["cfm"] * cfm_loss
            + weights["mae"] * mae_loss
            + weights["dict"] * dict_loss_value
            + weights["quantile"] * quantile_loss_value
            + weights["fft"] * fft_loss_value
            + weights["summary"] * summary_loss
            + weights["stimulus"] * stimulus_loss_value
            + weights["contrastive"] * contrastive_loss
            + weights["subject"] * subject_loss
        )

        run_diag = (
            self.compute_diagnostics
            if compute_diagnostics is None
            else bool(compute_diagnostics)
        )
        if run_diag:
            diag = representation_diagnostics(
                online_taps[-1], target_taps[-1], valid=valid
            )
        else:
            z_diag = zero.detach()
            diag = {
                "repr_std_mean": z_diag,
                "repr_std_min": z_diag,
                "repr_eff_rank": z_diag,
                "online_target_cos": z_diag,
            }

        return {
            "loss": total,
            "jepa_loss": jepa_loss,
            "vicreg_loss": vicreg,
            "sigreg_loss": sigreg,
            "visible_loss": visible_loss,
            "cfm_loss": cfm_loss,
            "mae_loss": mae_loss,
            "dict_loss": dict_loss_value,
            "quantile_loss": quantile_loss_value,
            "fft_loss": fft_loss_value,
            "summary_loss": summary_loss,
            "summary_view_loss": summary_view_loss,
            "stimulus_loss": stimulus_loss_value,
            "contrastive_loss": contrastive_loss,
            "subject_loss": subject_loss,
            "repr_std_mean": diag["repr_std_mean"],
            "repr_std_min": diag["repr_std_min"],
            "repr_eff_rank": diag["repr_eff_rank"],
            "online_target_cos": diag["online_target_cos"],
            "weights": weights,
            "mask": loss_mask,
            "reconstruct_mask": reconstruct_mask,
            "valid": valid,
        }
