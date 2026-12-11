"""Contract tests for the EEG trunk and its objective integration."""

import pytest
import torch

from neobert.eeg import (
    EEGBatch,
    EEGModelConfig,
    EEGNeoBERT,
    EEGPretrainObjective,
)


def small_config(**kwargs):
    defaults = dict(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=8,
    )
    defaults.update(kwargs)
    return EEGModelConfig(**defaults)


def make_batch(batch=2, times=2, channels=3, patch_len=8):
    torch.manual_seed(0)
    patches = torch.randn(batch, times, channels, patch_len)
    coords = torch.randn(batch, times, channels, 4) * 0.1
    coords[..., 3] = torch.arange(times).view(1, times, 1) * 0.5
    mask = torch.zeros(batch, times, channels, dtype=torch.bool)
    mask[..., 0] = True
    return patches, coords, mask


def test_forward_shapes_flat_and_nested():
    model = EEGNeoBERT(small_config())
    patches, coords, mask = make_batch()

    flat = model(
        patches.reshape(2, 6, 8),
        coords.reshape(2, 6, 4),
        mask=mask.reshape(2, 6),
        grid=(2, 3),
    )
    nested = model(patches, coords, mask=mask)

    assert len(flat) == 5
    for state in flat:
        assert state.shape == (2, 6, 32)
        assert torch.isfinite(state).all()
    for left, right in zip(flat, nested):
        torch.testing.assert_close(left, right)


def test_spd_whitening_does_not_leak_masked_patches():
    model = EEGNeoBERT(small_config(use_spd=True, spd_residual=False))
    patches, coords, mask = make_batch()
    changed = patches.clone()
    changed[mask] += 100.0

    original = model(patches, coords, mask=mask)
    modified = model(changed, coords, mask=mask)

    for left, right in zip(original, modified):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)


def test_padding_does_not_affect_valid_tokens():
    model = EEGNeoBERT(small_config())
    patches, coords, mask = make_batch(batch=1)
    base = model(patches, coords, mask=mask, grid=(2, 3))[-1]

    padded_patches = torch.cat([patches, torch.randn(1, 2, 1, 8)], dim=2)
    padded_coords = torch.cat([coords, torch.randn(1, 2, 1, 4)], dim=2)
    padded_mask = torch.cat(
        [mask, torch.zeros(1, 2, 1, dtype=torch.bool)], dim=2
    )
    valid = torch.ones(1, 2, 4, dtype=torch.bool)
    valid[..., 3] = False

    padded = model(
        padded_patches,
        padded_coords,
        mask=padded_mask,
        valid=valid,
        grid=(2, 4),
    )[-1]

    index = (
        torch.arange(2)[:, None] * 4 + torch.arange(3)[None, :]
    ).reshape(-1)
    torch.testing.assert_close(
        padded[:, index], base, atol=1e-5, rtol=1e-4
    )


def test_anchor_parameter_count():
    model = EEGNeoBERT(EEGModelConfig())
    count = sum(p.numel() for p in model.parameters())

    # Hybrid stem at patch_len=128 (locked recipe): 29.20M parameters.
    assert 29.1e6 < count < 29.4e6


def test_config_defaults_and_swiglu_width():
    config = EEGModelConfig()

    assert config.patch_len == 128
    assert config.stem_type == "hybrid"
    assert config.layer_types[:3] == ("t", "s", "t")
    assert [config.layer_types[i] for i in (3, 7, 11)] == ["f", "f", "f"]
    assert config.intermediate_width == 1200


def test_single_token_edge_case():
    model = EEGNeoBERT(small_config())
    patches = torch.randn(1, 1, 1, 8)
    coords = torch.randn(1, 1, 1, 4)

    states = model(patches, coords, grid=(1, 1))

    assert len(states) == 5
    for state in states:
        assert state.shape == (1, 1, 32)
        assert torch.isfinite(state).all()


def test_bad_grid_and_patch_length_are_rejected():
    model = EEGNeoBERT(small_config())
    coords = torch.randn(1, 1, 1, 4)

    with pytest.raises(ValueError, match="grid"):
        model(torch.randn(1, 1, 1, 8), coords, grid=(2, 2))
    with pytest.raises(ValueError, match="patch_len"):
        model(torch.randn(1, 1, 1, 4), coords, grid=(1, 1))


def test_mask_must_be_boolean():
    model = EEGNeoBERT(small_config())

    with pytest.raises(TypeError, match="boolean"):
        model(
            torch.randn(1, 1, 1, 8),
            torch.randn(1, 1, 1, 4),
            mask=torch.zeros(1, 1, 1),
            grid=(1, 1),
        )


def test_objective_integration():
    model = EEGNeoBERT(small_config())
    patches, coords, mask = make_batch()
    objective = EEGPretrainObjective(
        model,
        hidden_size=32,
        depths=(1, 2, 3),
        patch_len=8,
        predictor_size=16,
    )
    batch = EEGBatch(patches=patches, coords=coords, mask=mask)

    out = objective(batch)

    assert out["loss"].requires_grad
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    assert model.stem.proj.weight.grad is not None
    assert all(p.grad is None for p in objective.target.parameters())


def test_channel_independent_config():
    from neobert.eeg.block import SpatialAttention

    config = EEGModelConfig.channel_independent(
        num_hidden_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=8,
    )
    model = EEGNeoBERT(config)
    patches, coords, mask = make_batch()

    states = model(patches, coords, mask=mask)

    assert config.layer_types == ("t", "t", "t", "t")
    assert not any(isinstance(module, SpatialAttention) for module in model.modules())
    assert len(states) == 5


def test_register_tokens_do_not_change_contract():
    model = EEGNeoBERT(small_config(num_register_tokens=2))
    patches, coords, mask = make_batch()

    states = model(patches, coords, mask=mask)

    assert model.register_tokens is not None
    assert all(state.shape == (2, 6, 32) for state in states)
    states[-1].sum().backward()
    assert model.register_tokens.grad is not None


def test_drop_path_seed_and_eval_determinism():
    model = EEGNeoBERT(small_config(drop_path_rate=0.5))
    patches, coords, mask = make_batch()

    model.train()
    torch.manual_seed(0)
    first = model(patches, coords, mask=mask)[-1]
    torch.manual_seed(0)
    second = model(patches, coords, mask=mask)[-1]
    torch.manual_seed(1)
    third = model(patches, coords, mask=mask)[-1]
    torch.testing.assert_close(first, second)
    assert not torch.allclose(first, third)

    model.eval()
    left = model(patches, coords, mask=mask)[-1]
    right = model(patches, coords, mask=mask)[-1]
    torch.testing.assert_close(left, right)


def test_patch_len_64_and_patch_norm_path():
    model = EEGNeoBERT(small_config(patch_len=64, patch_norm=True))
    patches = torch.randn(2, 2, 3, 64)
    coords = torch.randn(2, 2, 3, 4) * 0.1
    mask = torch.zeros(2, 2, 3, dtype=torch.bool)
    mask[..., 0] = True

    states = model(patches, coords, mask=mask, grid=(2, 3))

    assert len(states) == 5
    assert states[-1].shape == (2, 6, 32)
    assert torch.isfinite(states[-1]).all()


def test_windowed_temporal_and_legendre_model_path():
    model = EEGNeoBERT(
        small_config(
            temporal_window=2,
            temporal_dilations=(1, 2),
            temporal_shifts=(0, 1),
            use_legendre=True,
        )
    )
    patches, coords, mask = make_batch()

    states = model(patches, coords, mask=mask)

    assert len(states) == 5
    assert states[-1].shape == (2, 6, 32)
    states[-1].sum().backward()
    assert model.stem.proj.weight.grad is not None
    assert model.encoder.layers[1].attn.legendre.weights.grad is not None


def test_query_unification_model_path():
    model = EEGNeoBERT(
        small_config(use_query_unification=True, num_queries=3)
    )
    patches, coords, mask = make_batch()

    states = model(patches, coords, mask=mask)

    assert states[-1].shape == (2, 6, 32)
    states[-1].sum().backward()
    assert model.stem.proj.weight.grad is not None
    assert model.encoder.layers[1].attn.queries.grad is not None


def test_final_norm_receives_gradients_with_final_depth_tap():
    model = EEGNeoBERT(small_config())
    patches, coords, mask = make_batch()
    objective = EEGPretrainObjective(
        model,
        hidden_size=32,
        depths=(1, 2, 4),
        patch_len=8,
        predictor_size=16,
    )
    out = objective(EEGBatch(patches=patches, coords=coords, mask=mask))
    out["loss"].backward()

    assert model.norm.weight.grad is not None
    assert torch.isfinite(model.norm.weight.grad).all()
    assert EEGPretrainObjective(EEGNeoBERT(EEGModelConfig())).depths[-1] == 12


def test_spd_whitening_backward_finite_with_multiple_masked_channels():
    model = EEGNeoBERT(small_config(use_spd=True, spd_residual=False))
    patches, coords, mask = make_batch(channels=4)
    mask[..., :2] = True
    patches.requires_grad_(True)

    states = model(patches, coords, mask=mask)
    states[-1].sum().backward()

    assert patches.grad is not None
    assert torch.isfinite(patches.grad).all()


def test_register_tokens_ignore_padded_channel_timestamps():
    model = EEGNeoBERT(small_config(num_register_tokens=2))
    patches, coords, mask = make_batch(batch=1)
    base = model(patches, coords, mask=mask, grid=(2, 3))[-1]

    padded_patches = torch.cat([patches, torch.zeros(1, 2, 1, 8)], dim=2)
    padded_coords = torch.cat([coords, torch.zeros(1, 2, 1, 4)], dim=2)
    padded_mask = torch.cat(
        [mask, torch.zeros(1, 2, 1, dtype=torch.bool)], dim=2
    )
    valid = torch.ones(1, 2, 4, dtype=torch.bool)
    valid[..., 3] = False

    padded = model(
        padded_patches,
        padded_coords,
        mask=padded_mask,
        valid=valid,
        grid=(2, 4),
    )[-1]
    index = (
        torch.arange(2)[:, None] * 4 + torch.arange(3)[None, :]
    ).reshape(-1)
    torch.testing.assert_close(
        padded[:, index], base, atol=1e-5, rtol=1e-4
    )


def test_hydra_and_oscillatory_ssm_model_and_objective_path():
    model = EEGNeoBERT(small_config(layer_types=("h", "s", "o", "f")))
    patches, coords, mask = make_batch()
    objective = EEGPretrainObjective(
        model,
        hidden_size=32,
        depths=(1, 2, 4),
        patch_len=8,
        predictor_size=16,
    )
    out = objective(EEGBatch(patches=patches, coords=coords, mask=mask))

    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.encoder.layers[0].attn.dt_fwd.weight.grad is not None
    assert model.encoder.layers[2].attn.log_omega.grad is not None
    assert model.norm.weight.grad is not None


def test_luna_eeg_neobert_per_channel_jepa_and_zero_leakage():
    from neobert.eeg import LUNAEGNeoBERT

    model = LUNAEGNeoBERT(small_config(num_queries=4, layer_types=("h", "s", "o", "f")))
    patches, coords, mask = make_batch(batch=2, times=3, channels=6, patch_len=8)
    # Fully mask time window 1 to exercise latent_mask_token + key masking.
    mask[:, 1, :] = True

    states = model(patches, coords, mask=mask)
    assert len(states) == 5
    assert all(s.shape == (2, 18, 32) for s in states)

    latents = model(patches, coords, mask=mask, return_latents=True)
    assert len(latents) == 5
    assert all(s.shape == (2, 12, 32) for s in latents)

    # Zero leakage: mutating masked patches must not change any output.
    changed = patches.clone()
    changed[mask] += 100.0
    for left, right in zip(states, model(changed, coords, mask=mask)):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)

    # Full EEGPretrainObjective integration + all key params receive grads.
    objective = EEGPretrainObjective(
        model,
        hidden_size=32,
        depths=(1, 2, 4),
        patch_len=8,
        predictor_size=16,
    )
    out = objective(EEGBatch(patches=patches, coords=coords, mask=mask))
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.stem.proj.weight.grad is not None
    assert model.latent_queries.grad is not None
    assert model.latent_mask_token.grad is not None
    assert model.norm.weight.grad is not None
    assert model.channel_decoder.wo.weight.grad is not None
