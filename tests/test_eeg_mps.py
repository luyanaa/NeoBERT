"""Metal MPS device / fp16 smoke tests (skipped without an MPS backend)."""

import pytest
import torch

from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Metal MPS is not available",
)

DEVICE = torch.device("mps")


def _config(**overrides):
    values = dict(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=8,
    )
    values.update(overrides)
    return EEGModelConfig(**values)


def _batch(dtype=torch.float32):
    torch.manual_seed(0)
    patches = torch.randn(2, 2, 3, 8, device=DEVICE, dtype=dtype)
    coords = torch.randn(2, 2, 3, 4, device=DEVICE) * 0.1
    mask = torch.zeros(2, 2, 3, dtype=torch.bool, device=DEVICE)
    mask[..., 0] = True
    return EEGBatch(patches=patches, coords=coords, mask=mask)


def _objective(model, **overrides):
    values = dict(
        hidden_size=32,
        depths=(1, 2, 3),
        patch_len=8,
        predictor_size=16,
    )
    values.update(overrides)
    return EEGPretrainObjective(model, **values).to(DEVICE)


def test_mps_fp32_objective_forward_backward():
    model = EEGNeoBERT(_config()).to(DEVICE)
    objective = _objective(model)

    out = objective(_batch())

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.stem.proj.weight.grad is not None
    assert objective.predictors[0].mlp[0].weight.grad is not None


def test_mps_fp16_trunk_objective_forward_backward():
    # Keep the target and heads in fp32; only the online trunk runs fp16.
    model = EEGNeoBERT(_config()).to(DEVICE).half()
    objective = _objective(model)
    batch = _batch(dtype=torch.float16)

    out = objective(batch)

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.stem.proj.weight.grad is not None
    assert model.stem.proj.weight.grad.dtype == torch.float16
    assert objective.predictors[0].mlp[0].weight.grad is not None


def test_mps_fp16_autocast_covers_summary_and_fft_heads():
    model = EEGNeoBERT(_config()).to(DEVICE)
    objective = _objective(
        model,
        use_fft=True,
        use_decoder=True,
        summary_weight=0.1,
        summary_depth=1,
        summary_heads=4,
        summary_intermediate_size=16,
    )

    with torch.autocast(device_type="mps", dtype=torch.float16):
        out = objective(_batch())

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.stem.proj.weight.grad is not None
    assert objective.fft_head.decoder[0].weight.grad is not None
    assert objective.summary.blocks[0].attn.qkv.weight.grad is not None


def test_mps_spd_whitening_uses_the_cpu_eigh_fallback():
    model = EEGNeoBERT(
        _config(use_spd=True, spd_residual=False)
    ).to(DEVICE)

    states = model(_batch().patches, _batch().coords)

    states[-1].float().sum().backward()
    assert states[-1].shape == (2, 6, 32)
    assert model.stem.proj.weight.grad is not None


def test_mps_fp16_autocast_sparse_context_mask_stays_finite():
    # Regression: one visible electrode per time window plus fully masked
    # temporal rows produced NaNs in MPS fp16 SDPA backward.
    model = EEGNeoBERT(_config()).to(DEVICE)
    objective = _objective(model)
    torch.manual_seed(0)
    patches = torch.randn(2, 4, 4, 8, device=DEVICE)
    coords = torch.randn(2, 4, 4, 4, device=DEVICE) * 0.1
    valid = torch.ones(2, 4, 4, dtype=torch.bool, device=DEVICE)
    mask = (
        torch.arange(4, device=DEVICE).view(1, 1, 4) != 0
    ).expand(2, 4, 4)

    with torch.autocast(device_type="mps", dtype=torch.float16):
        out = objective(
            EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid)
        )
    out["jepa_loss"].backward()

    assert torch.isfinite(out["jepa_loss"])
    for parameter in objective.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_mps_fp16_query_unification_and_multiview_summary():
    model = EEGNeoBERT(
        _config(use_query_unification=True, num_queries=3)
    ).to(DEVICE)
    objective = _objective(
        model,
        summary_weight=0.1,
        summary_depth=1,
        summary_heads=4,
        summary_intermediate_size=16,
        summary_views=1,
        teacher_mode="frozen",
    )

    with torch.autocast(device_type="mps", dtype=torch.float16):
        out = objective(_batch())

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.encoder.layers[1].attn.queries.grad is not None
    assert objective.summary.blocks[0].attn.qkv.weight.grad is not None
    assert torch.isfinite(out["summary_view_loss"])
