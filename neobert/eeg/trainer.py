"""Accelerate-based pretraining loop for the EEG backbone.

The loop owns the order that matters for JEPA:

1. sample a mask on the device from the scheduled ratios,
2. forward/backward the online trunk and heads,
3. step the optimizer and scheduler,
4. EMA-update the target trunk (and projection) on every synchronised step.

The data loader is deliberately external: it must yield ``EEGBatch`` objects or
mappings with ``patches`` ``(B, T_w, C, patch)``, ``coords`` ``(B, T_w, C, 4)``
and optional ``valid`` / ``patches2`` / ``coords2`` / ``subject_ids``.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType, ProjectConfiguration

from ..scheduler import get_scheduler
from .masking import EEGMasker, MaskSchedule
from .model import EEGModelConfig, EEGNeoBERT, LUNAEGNeoBERT
from .objectives import EEGBatch, EEGPretrainObjective

__all__ = ["EEGTrainer", "build_trainer", "trainer"]


class EEGTrainer:
    """Training loop around :class:`EEGPretrainObjective`.

    ``output_dir`` must match the accelerator project directory so resume can
    find ``checkpoints/`` and ``trainer_state.json``.
    """

    def __init__(
        self,
        objective: EEGPretrainObjective,
        masker: EEGMasker,
        schedule: MaskSchedule,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        accelerator: Accelerator,
        output_dir: str = "logs/eeg",
        max_steps: int = 100_000,
        grad_clip: float = 1.0,
        log_interval: int = 50,
        save_steps: int = 1000,
        resume: bool = False,
        seed: int = 0,
        subject_alpha: float = 0.0,
        subject_warmup_steps: int = 0,
        head_lr_scale: float = 1.0,
        head_group_indices: Optional[list] = None,
        autocast_dtype: Optional[torch.dtype] = None,
        eval_interval: int = 0,
        eval_max_batches: int = 50,
        verbose: bool = False,
    ):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if log_interval < 1:
            raise ValueError("log_interval must be >= 1")
        if save_steps < 0:
            raise ValueError("save_steps must be >= 0")
        if eval_interval < 0:
            raise ValueError("eval_interval must be >= 0")
        if eval_max_batches < 1:
            raise ValueError("eval_max_batches must be >= 1")

        self.accelerator = accelerator
        # Accelerate + DeepSpeed requires the dataloader to be passed in the
        # same prepare() call when batch sizes are set to 'auto'; defer prepare
        # to fit(dataloader) under DeepSpeed while keeping eager prepare else.
        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            self.objective = objective
            self.optimizer = optimizer
            self.scheduler = scheduler
            self._prepared = False
        else:
            self.objective, self.optimizer, self.scheduler = (
                accelerator.prepare(objective, optimizer, scheduler)
            )
            if getattr(self.scheduler, "step_with_optimizer", False):
                self.scheduler.step_with_optimizer = False
            self._prepared = True
        self.masker = masker.to(accelerator.device)
        self.schedule = schedule
        self.seed = int(seed)
        # Per-rank seed: identical masks on every rank waste mask diversity.
        self.generator = torch.Generator(device=accelerator.device).manual_seed(
            self.seed + accelerator.process_index
        )

        self.output_dir = output_dir
        self.max_steps = int(max_steps)
        self.grad_clip = float(grad_clip)
        self.log_interval = int(log_interval)
        self.save_steps = int(save_steps)
        self.eval_interval = int(eval_interval)
        self.eval_max_batches = int(eval_max_batches)
        self.verbose = bool(verbose)
        self.resume = bool(resume)
        self.subject_alpha = float(subject_alpha)
        self.subject_warmup_steps = int(subject_warmup_steps)
        # EEGPT/brain2qwerty use a separate predictor/decoder LR.  The
        # scheduler's eta_min is global, so rescale the head groups after each
        # scheduler step relative to the encoder group instead of relying on
        # the base_lr stored by the scheduler.
        self.head_lr_scale = float(head_lr_scale)
        self.head_group_indices = tuple(head_group_indices or ())
        # Accelerate 1.1 rejects mixed_precision='fp16' on MPS.  Keep the
        # model/optimizer in fp32 and use PyTorch autocast for the forward.
        self.autocast_dtype = autocast_dtype

        self.global_step = 0
        self.micro_step = 0
        self.epoch = 0
        self.epoch_step = 0
        self.last_mask: Optional[torch.Tensor] = None
        self.last_reconstruct_mask: Optional[torch.Tensor] = None
        self.last_loss: Optional[torch.Tensor] = None
        self.last_ratios = (0.0, 0.0)
        self.last_momentum = 0.0
        self.last_diagnostics: Dict[str, float] = {}
        self.last_eval_metrics: Dict[str, float] = {}
        self._interval_samples = 0
        self._interval_tokens = 0
        self._interval_start = time.perf_counter()
        os.makedirs(self.output_dir, exist_ok=True)

    def _prepare_batch(self, batch: Any) -> EEGBatch:
        if isinstance(batch, EEGBatch):
            patches = batch.patches
            coords = batch.coords
            valid = batch.valid
            reconstruct_mask = batch.reconstruct_mask
            patches2 = batch.patches2
            coords2 = batch.coords2
            subject_ids = batch.subject_ids
            stimulus = batch.stimulus
            stimulus_valid = batch.stimulus_valid
            target_patches = batch.target_patches
        elif isinstance(batch, Mapping):
            patches = batch["patches"]
            coords = batch["coords"]
            valid = batch.get("valid")
            reconstruct_mask = batch.get("reconstruct_mask")
            patches2 = batch.get("patches2")
            coords2 = batch.get("coords2")
            subject_ids = batch.get("subject_ids")
            stimulus = batch.get("stimulus")
            stimulus_valid = batch.get("stimulus_valid")
            target_patches = batch.get("target_patches")
        else:
            raise TypeError("batches must be EEGBatch objects or mappings")

        device = self.accelerator.device
        # Async host->device copies are only safe with pinned CUDA memory.
        # On MPS with unpinned CPU tensors, ``non_blocking=True`` lets Python
        # free/reuse the CPU buffer before Metal finishes the transfer,
        # corrupting ``coords``/``patches`` with NaN/garbage bytes.
        non_blocking = device.type == "cuda"
        patches = patches.to(device, non_blocking=non_blocking)
        coords = coords.to(device, non_blocking=non_blocking)
        if patches.dim() != 4:
            raise ValueError("patches must be (B, T_w, C, patch)")
        batch_size, times, channels, _ = patches.shape
        if tuple(coords.shape) != (batch_size, times, channels, 4):
            raise ValueError("coords must be (B, T_w, C, 4)")

        if valid is None:
            valid = torch.ones(
                batch_size, times, channels, dtype=torch.bool, device=device
            )
        else:
            valid = valid.to(device, non_blocking=non_blocking)
            if valid.shape == (batch_size, times * channels):
                valid = valid.reshape(batch_size, times, channels)
            elif tuple(valid.shape) != (batch_size, times, channels):
                raise ValueError("valid must be (B, T_w, C) or (B, T_w * C)")

        if patches2 is not None:
            patches2 = patches2.to(device, non_blocking=non_blocking)
        if coords2 is not None:
            coords2 = coords2.to(device, non_blocking=non_blocking)
        if subject_ids is not None:
            subject_ids = subject_ids.to(device, non_blocking=non_blocking)
        if stimulus is not None:
            stimulus = stimulus.to(device, non_blocking=non_blocking)
        if stimulus_valid is not None:
            stimulus_valid = stimulus_valid.to(device, non_blocking=non_blocking)
        if target_patches is not None:
            target_patches = target_patches.to(device, non_blocking=non_blocking)

        return EEGBatch(
            patches=patches,
            coords=coords,
            mask=torch.zeros_like(valid),
            valid=valid,
            reconstruct_mask=reconstruct_mask,
            patches2=patches2,
            coords2=coords2,
            subject_ids=subject_ids,
            stimulus=stimulus,
            stimulus_valid=stimulus_valid,
            target_patches=target_patches,
        )

    def _subject_alpha_at_step(self) -> float:
        if self.subject_warmup_steps <= 0:
            return self.subject_alpha
        progress = min(
            1.0, self.global_step / float(self.subject_warmup_steps)
        )
        return self.subject_alpha * progress

    def _apply_head_lr(self) -> None:
        if not self.head_group_indices or self.head_lr_scale == 1.0:
            return
        base = self.optimizer.param_groups[0]["lr"]
        for index in self.head_group_indices:
            self.optimizer.param_groups[index]["lr"] = (
                base * self.head_lr_scale
            )

    def _clip_gradients(self) -> Optional[torch.Tensor]:
        if self.grad_clip <= 0:
            return None
        # DeepSpeed performs gradient clipping inside the engine according to
        # ``gradient_clipping`` in the DeepSpeed JSON config.
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            return None
        unwrapped = self.accelerator.unwrap_model(self.objective)
        parameters = [p for p in unwrapped.parameters() if p.requires_grad]
        if parameters:
            return self.accelerator.clip_grad_norm_(parameters, self.grad_clip)
        return None

    def _deepspeed_fp32_params(self, module) -> Optional[list]:
        try:
            from deepspeed.utils import safe_get_full_fp32_param
        except ImportError:
            return None
        parameters = [
            safe_get_full_fp32_param(parameter)
            for parameter in module.parameters()
        ]
        if any(parameter is None for parameter in parameters):
            return None
        return parameters

    def _update_ema(self) -> float:
        unwrapped = self.accelerator.unwrap_model(self.objective)
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            trunk_params = self._deepspeed_fp32_params(unwrapped.trunk)
            proj_params = (
                self._deepspeed_fp32_params(unwrapped.projection)
                if unwrapped.projection is not None
                else None
            )
            if trunk_params is not None:
                return unwrapped.update_ema(
                    params=trunk_params,
                    projection_params=proj_params,
                    step=self.global_step,
                    total_steps=self.max_steps,
                )
        return unwrapped.update_ema(
            step=self.global_step, total_steps=self.max_steps
        )

    def _log(self, out: Dict[str, torch.Tensor]) -> None:
        names = (
            "loss",
            "jepa_loss",
            "vicreg_loss",
            "sigreg_loss",
            "visible_loss",
            "cfm_loss",
            "mae_loss",
            "dict_loss",
            "quantile_loss",
            "fft_loss",
            "summary_loss",
            "stimulus_loss",
            "contrastive_loss",
            "subject_loss",
        )
        diag_names = (
            "repr_std_mean",
            "repr_std_min",
            "repr_eff_rank",
            "online_target_cos",
        )
        all_names = names + diag_names
        values = torch.tensor(
            [
                float(out[name].detach()) if name in out else 0.0
                for name in all_names
            ],
            device=self.accelerator.device,
        )
        values = self.accelerator.reduce(values, reduction="mean")
        payload = {
            name: float(value) for name, value in zip(all_names, values)
        }
        self.last_diagnostics = {
            name: payload[name] for name in diag_names
        }
        now = time.perf_counter()
        dt = max(now - self._interval_start, 1e-6)
        payload.update(
            {
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                "mask_ratio": self.last_ratios[0],
                "channel_ratio": self.last_ratios[1],
                "actual_mask_ratio": float(
                    getattr(self.masker, "last_actual_mask_ratio", 0.0)
                ),
                "fully_masked_time_ratio": float(
                    getattr(self.masker, "last_fully_masked_time_ratio", 0.0)
                ),
                "ema_momentum": self.last_momentum,
                "epoch": float(self.epoch),
                "samples_per_sec": float(self._interval_samples) / dt,
                "tokens_per_sec": float(self._interval_tokens) / dt,
            }
        )
        self._interval_samples = 0
        self._interval_tokens = 0
        self._interval_start = now
        self.accelerator.log(payload, step=self.global_step)
        if self.verbose and self.accelerator.is_main_process:
            print(
                f"[step {self.global_step}/{self.max_steps}] "
                f"loss={payload['loss']:.4f} jepa={payload['jepa_loss']:.4f} "
                f"vicreg={payload['vicreg_loss']:.4f} sigreg={payload['sigreg_loss']:.4f} "
                f"eff_rank={payload['repr_eff_rank']:.1f} std_min={payload['repr_std_min']:.3f} "
                f"tok/s={payload['tokens_per_sec']:.0f}",
                flush=True,
            )

    def evaluate(
        self, val_dataloader, max_batches: Optional[int] = None
    ) -> Dict[str, float]:
        """Run deterministic validation with an isolated eval RNG."""
        limit = self.eval_max_batches if max_batches is None else int(max_batches)
        if limit < 1:
            raise ValueError("max_batches must be >= 1")
        eval_names = (
            "loss",
            "jepa_loss",
            "vicreg_loss",
            "repr_std_mean",
            "repr_std_min",
            "repr_eff_rank",
            "online_target_cos",
        )
        eval_gen = torch.Generator(device=self.accelerator.device).manual_seed(
            self.seed + 9999 + self.accelerator.process_index
        )
        mask_ratio, channel_ratio = self.schedule.at(
            self.global_step, self.max_steps
        )
        was_training = self.objective.training
        self.objective.eval()

        totals = torch.zeros(len(eval_names), device=self.accelerator.device)
        batches_run = 0
        with torch.no_grad():
            for batch in val_dataloader:
                if batches_run >= limit:
                    break
                batch = self._prepare_batch(batch)
                batch.mask = self.masker(
                    batch.valid,
                    mask_ratio,
                    channel_ratio,
                    generator=eval_gen,
                    coords=batch.coords,
                )
                reconstruction = getattr(
                    self.masker, "last_reconstruct_mask", None
                )
                batch.reconstruct_mask = (
                    reconstruction
                    if reconstruction is not None
                    else batch.mask
                )
                if self.autocast_dtype is None:
                    out = self.objective(
                        batch,
                        step=self.global_step,
                        total_steps=self.max_steps,
                        subject_alpha=self._subject_alpha_at_step(),
                    )
                else:
                    with torch.autocast(
                        device_type=self.accelerator.device.type,
                        dtype=self.autocast_dtype,
                    ):
                        out = self.objective(
                            batch,
                            step=self.global_step,
                            total_steps=self.max_steps,
                            subject_alpha=self._subject_alpha_at_step(),
                        )
                for i, name in enumerate(eval_names):
                    if name in out:
                        totals[i] += float(out[name].detach())
                batches_run += 1

        if was_training:
            self.objective.train()
        if batches_run == 0:
            return {}
        means = self.accelerator.reduce(
            totals / float(batches_run), reduction="mean"
        )
        metrics = {
            f"val/{name}": float(val) for name, val in zip(eval_names, means)
        }
        self.last_eval_metrics = metrics
        self.accelerator.log(metrics, step=self.global_step)
        return metrics

    def _rng_path(self) -> str:
        return os.path.join(
            self.output_dir,
            f"mask_rng_rank{self.accelerator.process_index}.pt",
        )

    def _save_state(self) -> None:
        self.accelerator.save_state()
        torch.save(self.generator.get_state().cpu(), self._rng_path())
        if self.accelerator.is_main_process:
            state = {
                "step": self.global_step,
                "micro_step": self.micro_step,
                "epoch": self.epoch,
                "epoch_step": self.epoch_step,
                "mask_ratio": self.last_ratios[0],
                "channel_ratio": self.last_ratios[1],
                "ema_momentum": self.last_momentum,
            }
            with open(
                os.path.join(self.output_dir, "trainer_state.json"), "w"
            ) as handle:
                json.dump(state, handle)

    def _load_state(self) -> Optional[dict]:
        path = os.path.join(self.output_dir, "trainer_state.json")
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        if not os.path.exists(path) or not os.path.isdir(checkpoint_dir):
            return None
        self.accelerator.load_state()
        if getattr(
            self.accelerator.project_configuration,
            "automatic_checkpoint_naming",
            False,
        ):
            existing = []
            for entry in os.listdir(checkpoint_dir):
                match = re.fullmatch(r"checkpoint_(\d+)", entry)
                if match:
                    existing.append(int(match.group(1)))
            if existing:
                self.accelerator.project_configuration.iteration = max(existing) + 1
        rng_path = self._rng_path()
        if os.path.exists(rng_path):
            rng_state = torch.load(
                rng_path, map_location="cpu", weights_only=True
            )
            self.generator.set_state(rng_state)
        with open(path) as handle:
            state = json.load(handle)
        self.global_step = int(state.get("step", 0))
        self.micro_step = int(state.get("micro_step", 0))
        self.epoch = int(state.get("epoch", 0))
        self.epoch_step = int(state.get("epoch_step", 0))
        return state

    def fit(self, dataloader, val_dataloader=None) -> int:
        """Run until ``max_steps`` optimizer steps have completed."""
        bucket_sampler = getattr(dataloader, "batch_sampler", None)
        is_bucket_sampler = bool(
            getattr(bucket_sampler, "is_distributed_bucket_sampler", False)
        )

        if not self._prepared:
            if is_bucket_sampler:
                # DistributedChannelBucketSampler already shards disjointly
                # across ranks and synchronizes buckets; never double-shard.
                ds_plugin = getattr(
                    self.accelerator.state, "deepspeed_plugin", None
                )
                if (
                    ds_plugin is not None
                    and isinstance(getattr(ds_plugin, "deepspeed_config", None), dict)
                    and ds_plugin.deepspeed_config.get(
                        "train_micro_batch_size_per_gpu"
                    )
                    == "auto"
                ):
                    ds_plugin.deepspeed_config[
                        "train_micro_batch_size_per_gpu"
                    ] = int(getattr(bucket_sampler, "batch_size", 1))
                (
                    self.objective,
                    self.optimizer,
                    self.scheduler,
                ) = self.accelerator.prepare(
                    self.objective, self.optimizer, self.scheduler
                )
            else:
                (
                    self.objective,
                    self.optimizer,
                    dataloader,
                    self.scheduler,
                ) = self.accelerator.prepare(
                    self.objective, self.optimizer, dataloader, self.scheduler
                )
            if getattr(self.scheduler, "step_with_optimizer", False):
                self.scheduler.step_with_optimizer = False
            self._prepared = True
        elif not is_bucket_sampler:
            dataloader = self.accelerator.prepare(dataloader)

        resumed_loader = None
        resumed_bucket = False
        if self.resume:
            state = self._load_state()
            if state is not None:
                if is_bucket_sampler:
                    bucket_sampler.set_epoch(self.epoch)
                    bucket_sampler.set_step_offset(self.epoch_step)
                    resumed_bucket = True
                elif state.get("micro_step"):
                    try:
                        length = len(dataloader)
                    except TypeError:
                        length = None
                    if length:
                        skip = int(state["micro_step"]) % length
                        if skip > 0:
                            resumed_loader = self.accelerator.skip_first_batches(
                                dataloader, skip
                            )

        self.objective.train()
        self._interval_start = time.perf_counter()
        self.accelerator.wait_for_everyone()

        first_pass = True
        while self.global_step < self.max_steps:
            progressed = False
            step_before_pass = self.global_step
            if is_bucket_sampler and not (first_pass and resumed_bucket):
                bucket_sampler.set_epoch(self.epoch)
                bucket_sampler.set_step_offset(0)
            active_loader = (
                resumed_loader
                if (first_pass and resumed_loader is not None)
                else dataloader
            )
            first_pass = False
            for batch in active_loader:
                if self.global_step >= self.max_steps:
                    break
                progressed = True
                batch = self._prepare_batch(batch)
                self._interval_samples += int(batch.patches.shape[0])
                self._interval_tokens += int(batch.valid.sum().item())
                mask_ratio, channel_ratio = self.schedule.at(
                    self.global_step, self.max_steps
                )
                batch.mask = self.masker(
                    batch.valid,
                    mask_ratio,
                    channel_ratio,
                    generator=self.generator,
                    coords=batch.coords,
                )
                # EEGPT uses a sparse reconstruction target (20% of the
                # non-context channels); the channel-context masker exposes it
                # separately from the representation mask.
                reconstruction = getattr(
                    self.masker, "last_reconstruct_mask", None
                )
                batch.reconstruct_mask = (
                    reconstruction
                    if reconstruction is not None
                    else batch.mask
                )
                self.last_mask = batch.mask.detach()
                self.last_reconstruct_mask = (
                    batch.reconstruct_mask.detach()
                )
                self.last_ratios = (
                    self.masker.last_ratio,
                    self.masker.last_channel_ratio,
                )

                with self.accelerator.accumulate(self.objective):
                    need_diag = (
                        self.accelerator.sync_gradients
                        and (self.global_step + 1) % self.log_interval == 0
                    )
                    if self.autocast_dtype is None:
                        out = self.objective(
                            batch,
                            step=self.global_step,
                            total_steps=self.max_steps,
                            subject_alpha=self._subject_alpha_at_step(),
                            compute_diagnostics=need_diag,
                        )
                    else:
                        with torch.autocast(
                            device_type=self.accelerator.device.type,
                            dtype=self.autocast_dtype,
                        ):
                            out = self.objective(
                                batch,
                                step=self.global_step,
                                total_steps=self.max_steps,
                                subject_alpha=self._subject_alpha_at_step(),
                                compute_diagnostics=need_diag,
                            )
                    self.last_loss = out["loss"].detach()
                    if bool(torch.isfinite(self.last_loss)):
                        self.accelerator.backward(out["loss"])
                    elif self.verbose and self.accelerator.is_main_process:
                        print(
                            f"[warn] step {self.global_step} micro {self.micro_step}: "
                            f"non-finite forward loss "
                            f"(loss={float(self.last_loss):.4g}, "
                            f"jepa={float(out['jepa_loss'].detach()):.4g}, "
                            f"vicreg={float(out['vicreg_loss'].detach()):.4g}, "
                            f"sigreg={float(out['sigreg_loss'].detach()):.4g}, "
                            f"n_mask={int(out['mask'].sum().item())})",
                            flush=True,
                        )
                    synced = self.accelerator.sync_gradients
                    step_skipped = False
                    if synced:
                        grad_norm = self._clip_gradients()
                        nonfinite = (
                            not bool(torch.isfinite(self.last_loss))
                            or (
                                grad_norm is not None
                                and not bool(torch.isfinite(grad_norm))
                            )
                        )
                        if self.accelerator.num_processes > 1:
                            nf_flag = torch.tensor(
                                1.0 if nonfinite else 0.0,
                                device=self.accelerator.device,
                            )
                            nonfinite = (
                                float(
                                    self.accelerator.reduce(
                                        nf_flag, reduction="sum"
                                    )
                                )
                                > 0.0
                            )
                        if nonfinite:
                            step_skipped = True
                            if self.verbose and self.accelerator.is_main_process:
                                bad_params = [
                                    name
                                    for name, p in self.accelerator.unwrap_model(
                                        self.objective
                                    ).named_parameters()
                                    if p.grad is not None
                                    and not bool(torch.isfinite(p.grad).all())
                                ][:3]
                                print(
                                    f"[warn] step {self.global_step}: skipping non-finite "
                                    f"update (loss={float(self.last_loss):.4g}, "
                                    f"jepa={float(out['jepa_loss'].detach()):.4g}, "
                                    f"vicreg={float(out['vicreg_loss'].detach()):.4g}, "
                                    f"sigreg={float(out['sigreg_loss'].detach()):.4g}, "
                                    f"n_mask={int(out['mask'].sum().item())}, "
                                    f"grad_norm={float(grad_norm) if grad_norm is not None else float('nan'):.4g}, "
                                    f"bad_grads={bad_params})",
                                    flush=True,
                                )
                        else:
                            self.optimizer.step()
                            step_skipped = bool(
                                getattr(
                                    self.accelerator,
                                    "optimizer_step_was_skipped",
                                    False,
                                )
                            )
                            if not step_skipped:
                                self.scheduler.step()
                                self._apply_head_lr()
                                self.global_step += 1
                                self.last_momentum = self._update_ema()
                        self.optimizer.zero_grad(set_to_none=True)

                self.micro_step += 1
                self.epoch_step += 1
                if synced and not step_skipped:
                    if self.global_step % self.log_interval == 0:
                        self._log(out)
                    if (
                        val_dataloader is not None
                        and self.eval_interval > 0
                        and self.global_step % self.eval_interval == 0
                    ):
                        self.evaluate(val_dataloader)
                    if self.save_steps and self.global_step % self.save_steps == 0:
                        self._save_state()
                if self.global_step >= self.max_steps:
                    break
            if not progressed:
                break
            if self.global_step == step_before_pass:
                # The loader ended mid-accumulation and no optimizer step was
                # taken; stop instead of looping over the same remainder.
                break
            if self.global_step < self.max_steps:
                self.epoch += 1
                self.epoch_step = 0

        if (
            self.save_steps
            and self.global_step > 0
            and self.global_step % self.save_steps != 0
        ):
            self._save_state()
        self.accelerator.end_training()
        return self.global_step


def _get(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        return config[key]
    return getattr(config, key)


def _as_dict(config: Any) -> dict:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    return dict(config)


def build_trainer(
    cfg: Any,
    accelerator: Optional[Accelerator] = None,
    initial_state_hook: Optional[Callable[[nn.Module], None]] = None,
) -> EEGTrainer:
    """Construct model, objective, masker and optimizer from a config mapping.

    ``initial_state_hook`` receives the freshly built online encoder before any
    optimisation step, so callers can keep an init-matched control.
    """
    model_cfg = _as_dict(_get(cfg, "model"))
    model_type = str(model_cfg.pop("model_type", "neobert")).lower()
    if model_type == "neobert":
        model = EEGNeoBERT(EEGModelConfig(**model_cfg))
    elif model_type == "luna":
        model = LUNAEGNeoBERT(EEGModelConfig(**model_cfg))
    else:
        raise ValueError("model.model_type must be 'neobert' or 'luna'")

    if initial_state_hook is not None:
        initial_state_hook(model)

    objective_cfg = _as_dict(_get(cfg, "objective"))
    objective_cfg.setdefault("hidden_size", model_cfg["hidden_size"])
    objective_cfg.setdefault("patch_len", model_cfg["patch_len"])
    objective = EEGPretrainObjective(model, **objective_cfg)

    masker = EEGMasker(**_as_dict(_get(cfg, "masking")))
    schedule = MaskSchedule(**_as_dict(_get(cfg, "schedule")))

    trainer_cfg = _as_dict(_get(cfg, "trainer"))
    optimizer_cfg = _as_dict(_get(cfg, "optimizer"))
    # LaBraM optimizer hygiene (optim_factory.py:get_parameter_groups): no
    # weight decay on norms, biases or 1-D parameters.
    weight_decay = float(optimizer_cfg.pop("weight_decay", 0.0))
    head_lr = optimizer_cfg.pop("head_lr", None)
    base_lr = float(optimizer_cfg["lr"])
    if base_lr <= 0:
        raise ValueError("optimizer.lr must be positive")
    parameters = []
    for name, parameter in objective.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = (
            parameter.ndim <= 1
            or name.endswith(".bias")
            or "mask_token" in name
            or "register_tokens" in name
        )
        parameters.append((name, parameter, no_decay))

    if head_lr is None:
        decay = [p for _, p, no_decay in parameters if not no_decay]
        no_decay = [p for _, p, no_decay in parameters if no_decay]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        head_group_indices = []
        head_lr_scale = 1.0
    else:
        head_lr = float(head_lr)
        if head_lr <= 0:
            raise ValueError("optimizer.head_lr must be positive")
        # Encoder groups first so group 0 remains the reference LR.
        grouped = {
            ("encoder", False): [],
            ("encoder", True): [],
            ("head", False): [],
            ("head", True): [],
        }
        for name, parameter, no_decay in parameters:
            scope = "encoder" if name.startswith("trunk.") else "head"
            grouped[(scope, no_decay)].append(parameter)
        groups = []
        for scope in ("encoder", "head"):
            for no_decay_flag in (False, True):
                group = {
                    "params": grouped[(scope, no_decay_flag)],
                    "weight_decay": 0.0 if no_decay_flag else weight_decay,
                }
                if scope == "head":
                    group["lr"] = head_lr
                groups.append(group)
        head_group_indices = [2, 3]
        head_lr_scale = head_lr / base_lr
    optimizer = torch.optim.AdamW(groups, **optimizer_cfg)
    scheduler = get_scheduler(
        optimizer=optimizer,
        lr=optimizer_cfg["lr"],
        **_as_dict(_get(cfg, "scheduler")),
    )

    output_dir = trainer_cfg.get("output_dir", "logs/eeg")
    requested_precision = trainer_cfg.get("mixed_precision", "no")
    autocast_dtype = None
    # Accelerate 1.1 only enables fp16 AMP on CUDA; fall back to PyTorch
    # autocast on Apple Metal instead of raising at Accelerator construction.
    wants_fp16 = str(requested_precision).lower() == "fp16"
    if accelerator is not None:
        if wants_fp16 and accelerator.device.type == "mps":
            autocast_dtype = torch.float16
    elif (
        wants_fp16
        and torch.backends.mps.is_available()
        and not torch.cuda.is_available()
    ):
        requested_precision = "no"
        autocast_dtype = torch.float16
    if accelerator is None:
        project_config = ProjectConfiguration(
            output_dir,
            automatic_checkpoint_naming=True,
            total_limit=trainer_cfg.get("max_checkpoints", 3),
        )
        accelerator = Accelerator(
            gradient_accumulation_steps=trainer_cfg.get(
                "gradient_accumulation_steps", 1
            ),
            mixed_precision=requested_precision,
            log_with=trainer_cfg.get("log_with"),
            step_scheduler_with_optimizer=False,
            project_config=project_config,
        )

    kwargs = {
        key: trainer_cfg[key]
        for key in (
            "max_steps",
            "grad_clip",
            "log_interval",
            "save_steps",
            "eval_interval",
            "eval_max_batches",
            "resume",
            "seed",
            "subject_alpha",
            "subject_warmup_steps",
            "verbose",
        )
        if key in trainer_cfg
    }
    kwargs["head_lr_scale"] = head_lr_scale
    kwargs["head_group_indices"] = head_group_indices
    kwargs["autocast_dtype"] = autocast_dtype
    return EEGTrainer(
        objective,
        masker,
        schedule,
        optimizer,
        scheduler,
        accelerator,
        output_dir=output_dir,
        **kwargs,
    )


def trainer(cfg: Any, dataloader, accelerator: Optional[Accelerator] = None) -> EEGTrainer:
    """Build and run the trainer until ``max_steps`` (or the loader ends)."""
    instance = build_trainer(cfg, accelerator)
    instance.fit(dataloader)
    return instance
