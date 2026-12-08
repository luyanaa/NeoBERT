"""Contract tests for the accelerate training loop."""

import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from torch.utils.data import DataLoader

from neobert.eeg import (
    EEGMasker,
    EEGModelConfig,
    EEGNeoBERT,
    EEGPretrainObjective,
    MaskSchedule,
)
from neobert.eeg.trainer import EEGTrainer, build_trainer

HIDDEN = 16
PATCH = 4
CHANNELS = 4
TIMES = 2


def make_config():
    return EEGModelConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=32,
        patch_len=PATCH,
    )


def make_batch(times=TIMES, channels=CHANNELS, pad=False):
    torch.manual_seed(0)
    valid = torch.ones(2, times, channels, dtype=torch.bool)
    if pad:
        valid[..., -1] = False
    return {
        "patches": torch.randn(2, times, channels, PATCH),
        "coords": torch.randn(2, times, channels, 4) * 0.05,
        "valid": valid,
    }


def make_objective():
    return EEGPretrainObjective(
        EEGNeoBERT(make_config()),
        hidden_size=HIDDEN,
        depths=(1, 2, 3),
        patch_len=PATCH,
        predictor_size=8,
    )


def make_masker():
    return EEGMasker(
        span_choices=(2,),
        span_prob=0.0,
        channel_prob=1.0,
        bilateral_prob=0.0,
    )


def make_schedule():
    return MaskSchedule(
        start_ratio=0.5,
        end_ratio=0.5,
        start_channel_ratio=0.5,
        end_channel_ratio=0.5,
    )


def make_optimizer(objective):
    return torch.optim.AdamW(
        [p for p in objective.parameters() if p.requires_grad], lr=1e-2
    )


def make_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)


def make_loader(batches):
    return DataLoader(batches, batch_size=None, collate_fn=lambda item: item)


def test_fit_accumulates_updates_ema_and_masks(tmp_path):
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=2, mixed_precision="no"
    )
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    before = objective.target.module.stem.proj.weight.detach().clone()

    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=2,
        log_interval=1,
        save_steps=0,
    )
    loader = make_loader([make_batch(pad=True) for _ in range(4)])

    steps = trainer.fit(loader)

    assert steps == 2
    assert trainer.global_step == 2
    assert trainer.micro_step == 4
    assert getattr(trainer.scheduler, "step_with_optimizer", False) is False
    after = accelerator.unwrap_model(trainer.objective).target.module.stem.proj.weight
    assert not torch.equal(before, after)
    assert 0.999 <= trainer.last_momentum <= 0.9999
    assert trainer.last_ratios == (0.5, 0.5)
    assert trainer.last_mask.shape == (2, TIMES, CHANNELS)
    assert trainer.last_mask[..., -1].sum() == 0


def test_fit_stops_at_max_steps(tmp_path):
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=2, mixed_precision="no"
    )
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=0,
    )

    steps = trainer.fit(make_loader([make_batch() for _ in range(4)]))

    assert steps == 1
    assert trainer.micro_step == 2


def test_build_trainer_from_mapping(tmp_path):
    cfg = {
        "model": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "patch_len": PATCH,
        },
        "objective": {"depths": [1, 2, 3], "predictor_size": 8},
        "masking": {
            "span_choices": [2],
            "span_prob": 0.0,
            "channel_prob": 1.0,
            "bilateral_prob": 0.0,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.5,
            "end_channel_ratio": 0.5,
        },
        "trainer": {
            "max_steps": 1,
            "output_dir": str(tmp_path),
            "gradient_accumulation_steps": 1,
            "save_steps": 0,
        },
        "optimizer": {"lr": 1e-3},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": 10,
        },
    }
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1)

    trainer = build_trainer(cfg, accelerator)

    assert trainer.max_steps == 1
    assert isinstance(trainer.masker, EEGMasker)
    assert trainer.objective is not None


def test_checkpoint_writes_trainer_state(tmp_path):
    project = ProjectConfiguration(
        str(tmp_path), automatic_checkpoint_naming=True, total_limit=1
    )
    accelerator = Accelerator(
        cpu=True,
        gradient_accumulation_steps=1,
        mixed_precision="no",
        project_config=project,
    )
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=1,
    )

    trainer.fit(make_loader([make_batch()]))

    assert (tmp_path / "trainer_state.json").exists()
    assert (tmp_path / "checkpoints").is_dir()


def test_invalid_loop_parameters(tmp_path):
    accelerator = Accelerator(cpu=True)
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)

    with pytest.raises(ValueError, match="max_steps"):
        EEGTrainer(
            objective,
            make_masker(),
            make_schedule(),
            optimizer,
            scheduler,
            accelerator,
            output_dir=str(tmp_path),
            max_steps=0,
        )


def test_build_trainer_uses_no_decay_groups(tmp_path):
    cfg = {
        "model": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "patch_len": PATCH,
        },
        "objective": {"depths": [1, 2, 3], "predictor_size": 8},
        "masking": {
            "span_choices": [2],
            "span_prob": 0.0,
            "channel_prob": 1.0,
            "bilateral_prob": 0.0,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.5,
            "end_channel_ratio": 0.5,
        },
        "trainer": {
            "max_steps": 1,
            "output_dir": str(tmp_path),
            "gradient_accumulation_steps": 1,
            "save_steps": 0,
        },
        "optimizer": {"lr": 1e-3, "weight_decay": 0.1},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": 10,
        },
    }
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1)
    trainer = build_trainer(cfg, accelerator)
    groups = trainer.optimizer.param_groups

    assert any(group["weight_decay"] == 0.1 for group in groups)
    assert any(group["weight_decay"] == 0.0 for group in groups)

    unwrapped = accelerator.unwrap_model(trainer.objective)
    no_decay = {
        id(parameter)
        for group in groups
        if group["weight_decay"] == 0.0
        for parameter in group["params"]
    }
    decay = {
        id(parameter)
        for group in groups
        if group["weight_decay"] == 0.1
        for parameter in group["params"]
    }
    assert id(unwrapped.trunk.mask_token) in no_decay
    assert id(unwrapped.trunk.stem.norm.weight) in no_decay
    assert id(unwrapped.trunk.stem.proj.weight) in decay


def test_channel_context_masking_sets_sparse_reconstruction_mask(tmp_path):
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1)
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        context_channels=2,
        whole_time_prob=1.0,
        extra_target_ratio=0.0,
    )
    trainer = EEGTrainer(
        objective,
        masker,
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=0,
    )

    trainer.fit(make_loader([make_batch()]))

    mask = trainer.last_mask
    reconstruct = trainer.last_reconstruct_mask
    assert mask is not None and reconstruct is not None
    assert not (reconstruct & ~mask).any()
    whole = mask.all(dim=-1)
    assert whole.any()
    assert torch.equal(reconstruct[whole], mask[whole])


def test_head_lr_groups_are_rescaled_with_the_encoder(tmp_path):
    cfg = {
        "model": {
            "hidden_size": HIDDEN,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "patch_len": PATCH,
        },
        "objective": {"depths": [1, 2, 3], "predictor_size": 8},
        "masking": {
            "span_choices": [2],
            "span_prob": 0.0,
            "channel_prob": 1.0,
            "bilateral_prob": 0.0,
        },
        "schedule": {
            "start_ratio": 0.5,
            "end_ratio": 0.5,
            "start_channel_ratio": 0.5,
            "end_channel_ratio": 0.5,
        },
        "trainer": {
            "max_steps": 1,
            "output_dir": str(tmp_path),
            "gradient_accumulation_steps": 1,
            "save_steps": 0,
        },
        "optimizer": {"lr": 1e-3, "head_lr": 5e-3},
        "scheduler": {
            "decay": "cosine",
            "warmup_steps": 1,
            "decay_steps": 10,
        },
    }
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=1)
    trainer = build_trainer(cfg, accelerator)
    assert trainer.head_group_indices == (2, 3)

    trainer.fit(make_loader([make_batch()]))

    groups = trainer.optimizer.param_groups
    base = groups[0]["lr"]
    for index in trainer.head_group_indices:
        assert groups[index]["lr"] == pytest.approx(
            base * trainer.head_lr_scale
        )


def test_trainer_logs_jepa_collapse_diagnostics(tmp_path):
    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=1, mixed_precision="no"
    )
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=0,
    )

    trainer.fit(make_loader([make_batch()]))

    assert set(trainer.last_diagnostics) == {
        "repr_std_mean",
        "repr_std_min",
        "repr_eff_rank",
        "online_target_cos",
    }
    assert trainer.last_diagnostics["repr_std_mean"] >= 0.0
    assert trainer.last_diagnostics["repr_eff_rank"] >= 0.0
    assert -1.01 <= trainer.last_diagnostics["online_target_cos"] <= 1.01


def test_deepspeed_deferred_prepare_and_skipped_step_guard(tmp_path):
    from accelerate.utils import DistributedType

    accelerator = Accelerator(
        cpu=True, gradient_accumulation_steps=1, mixed_precision="no"
    )
    prepare_calls = []
    orig_prepare = accelerator.prepare

    def cpu_prepare(*args, **kwargs):
        prepare_calls.append(len(args))
        # Switch back to NO so Accelerate's CPU backward runs without a real
        # DeepSpeed engine while still exercising the deferred 4-arg prepare.
        accelerator.state.distributed_type = DistributedType.NO
        return orig_prepare(*args, **kwargs)

    accelerator.state.distributed_type = DistributedType.DEEPSPEED
    accelerator.prepare = cpu_prepare

    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=0,
    )
    assert trainer._prepared is False
    assert prepare_calls == []

    steps = trainer.fit(make_loader([make_batch()]))

    assert trainer._prepared is True
    assert prepare_calls == [4]
    assert steps == 1


def test_scheduler_reaches_final_ratio_at_decay_steps():
    from neobert.scheduler import get_scheduler

    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([param], lr=1.0)
    sched = get_scheduler(
        opt,
        lr=1.0,
        decay="cosine",
        warmup_steps=10,
        decay_steps=50,
        final_ratio=0.1,
    )
    for _ in range(50):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1, abs=1e-4)


def test_checkpoint_saves_mask_rng_and_tracks_actual_mask_ratio(tmp_path):
    project = ProjectConfiguration(
        str(tmp_path), automatic_checkpoint_naming=True, total_limit=1
    )
    accelerator = Accelerator(
        cpu=True,
        gradient_accumulation_steps=1,
        mixed_precision="no",
        project_config=project,
    )
    objective = make_objective()
    optimizer = make_optimizer(objective)
    scheduler = make_scheduler(optimizer)
    trainer = EEGTrainer(
        objective,
        make_masker(),
        make_schedule(),
        optimizer,
        scheduler,
        accelerator,
        output_dir=str(tmp_path),
        max_steps=1,
        log_interval=1,
        save_steps=1,
    )

    trainer.fit(make_loader([make_batch()]))

    assert (tmp_path / "mask_rng_rank0.pt").exists()
    assert 0.0 < trainer.masker.last_actual_mask_ratio < 1.0
