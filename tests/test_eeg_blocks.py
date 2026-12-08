"""Contract tests for factorised spatial/temporal blocks."""

import pytest
import torch

from neobert.eeg.block import (
    DropPath,
    FullAttention,
    HybridStack,
    LayerScale,
    LegendreBias,
    QueryUnification,
    SpatialAttention,
    TemporalAttention,
    TransformerBlock,
)

HIDDEN = 16
HEADS = 4
TIME = 3
CHANNELS = 5


def make_inputs(batch: int = 2):
    torch.manual_seed(0)
    x = torch.randn(batch, TIME, CHANNELS, HIDDEN)
    coords = torch.randn(batch, TIME, CHANNELS, 4)
    coords[..., 3] = torch.arange(TIME).view(1, TIME, 1) * 0.5
    key_valid = torch.ones(batch, TIME, CHANNELS, dtype=torch.bool)
    return x, coords, key_valid


def test_spatial_attention_shape_and_grad():
    attention = SpatialAttention(HIDDEN, HEADS)
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = attention(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_temporal_attention_shape_and_grad():
    attention = TemporalAttention(HIDDEN, HEADS)
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = attention(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_spatial_masked_key_does_not_affect_valid_queries():
    x, coords, key_valid = make_inputs()
    key_valid[0, 0, 1] = False
    changed = x.clone()
    changed[0, 0, 1] += 100.0

    attention = SpatialAttention(HIDDEN, HEADS)
    out = attention(x, coords, key_valid)
    out_changed = attention(changed, coords, key_valid)

    torch.testing.assert_close(
        out[key_valid], out_changed[key_valid], atol=1e-5, rtol=1e-4
    )


def test_temporal_masked_key_does_not_affect_valid_queries():
    x, coords, key_valid = make_inputs()
    key_valid[0, 1, 0] = False
    changed = x.clone()
    changed[0, 1, 0] += 100.0

    attention = TemporalAttention(HIDDEN, HEADS)
    out = attention(x, coords, key_valid)
    out_changed = attention(changed, coords, key_valid)

    torch.testing.assert_close(
        out[key_valid], out_changed[key_valid], atol=1e-5, rtol=1e-4
    )


def test_spatial_attention_is_channel_permutation_equivariant():
    x, coords, key_valid = make_inputs()
    perm = torch.tensor([2, 0, 4, 1, 3])

    attention = SpatialAttention(HIDDEN, HEADS)
    out = attention(x, coords, key_valid)
    permuted = attention(
        x[:, :, perm], coords[:, :, perm], key_valid[:, :, perm]
    )

    torch.testing.assert_close(
        permuted, out[:, :, perm], atol=1e-5, rtol=1e-4
    )


def test_temporal_attention_is_time_translation_invariant():
    x, coords, key_valid = make_inputs()
    shifted_coords = coords.clone()
    shifted_coords[..., 3] += 7.0

    attention = TemporalAttention(HIDDEN, HEADS)
    out = attention(x, coords, key_valid)
    out_shifted = attention(x, shifted_coords, key_valid)

    torch.testing.assert_close(out, out_shifted, atol=1e-5, rtol=1e-4)


def test_fully_masked_rows_stay_finite():
    x, coords, key_valid = make_inputs()
    key_valid.zero_()

    for attention in (
        SpatialAttention(HIDDEN, HEADS),
        TemporalAttention(HIDDEN, HEADS),
    ):
        out = attention(x, coords, key_valid)
        assert torch.isfinite(out).all()


def test_hybrid_stack_returns_one_state_per_layer():
    x, coords, key_valid = make_inputs()
    stack = HybridStack(("t", "s", "t", "s"), HIDDEN, HEADS, 32)

    states = stack(x, coords, key_valid)

    assert len(states) == 4
    for state in states:
        assert state.shape == x.shape
        assert torch.isfinite(state).all()


def test_invalid_block_kind():
    with pytest.raises(ValueError, match="'s'"):
        TransformerBlock("x", HIDDEN, HEADS, 32)


def test_drop_path_and_layer_scale():
    drop = DropPath(0.5)
    x = torch.ones(16, 4)

    drop.eval()
    assert torch.equal(drop(x), x)

    drop.train()
    torch.manual_seed(0)
    y = drop(x)
    assert not torch.equal(y, x)
    assert torch.all((y == 0.0) | (y == 2.0))

    scale = LayerScale(4, init=0.1)
    torch.testing.assert_close(
        scale(torch.ones(2, 4)), torch.full((2, 4), 0.1)
    )


def test_temporal_block_with_qk_norm_and_depthwise_conv():
    block = TransformerBlock(
        "t",
        HIDDEN,
        HEADS,
        32,
        qk_norm=True,
        layer_scale_init=0.1,
        drop_path_rate=0.0,
        conv_kernel=5,
    )
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = block(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert block.conv is not None
    assert block.attn.q_norm is not None


def test_spatial_block_rejects_temporal_conv():
    with pytest.raises(ValueError, match="temporal"):
        TransformerBlock("s", HIDDEN, HEADS, 32, conv_kernel=5)


def test_full_attention_shape_and_grad():
    attention = FullAttention(HIDDEN, HEADS)
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = attention(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_windowed_temporal_attention_shape_and_grad():
    attention = TemporalAttention(
        HIDDEN, HEADS, window=2, dilation=2, shift=1
    )
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = attention(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_legendre_bias_and_spatial_attention():
    bias = LegendreBias(degree=4)
    _, coords, _ = make_inputs()
    out = bias(coords)
    assert out.shape == (2, TIME, CHANNELS, CHANNELS)
    torch.testing.assert_close(out, torch.zeros_like(out))

    attention = SpatialAttention(
        HIDDEN, HEADS, use_legendre=True, legendre_degree=4
    )
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)
    out = attention(x, coords, key_valid)
    out.sum().backward()
    assert attention.legendre.weights.grad is not None
    assert torch.isfinite(attention.legendre.weights.grad).all()


def test_hybrid_stack_supports_full_and_windowed_layers():
    x, coords, key_valid = make_inputs()
    stack = HybridStack(
        ("t", "s", "f"),
        HIDDEN,
        HEADS,
        32,
        temporal_window=2,
        use_legendre=True,
    )
    states = stack(x, coords, key_valid)

    assert len(states) == 3
    assert all(state.shape == x.shape for state in states)


def test_query_unification_shape_and_grad():
    attention = QueryUnification(HIDDEN, HEADS, num_queries=3)
    x, coords, key_valid = make_inputs()
    x.requires_grad_(True)

    out = attention(x, coords, key_valid)

    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert attention.queries.grad is not None
    assert torch.isfinite(attention.queries.grad).all()


def test_hybrid_stack_can_use_query_unification():
    x, coords, key_valid = make_inputs()
    stack = HybridStack(
        ("s", "t", "f"),
        HIDDEN,
        HEADS,
        32,
        use_query_unification=True,
        num_queries=3,
    )

    states = stack(x, coords, key_valid)

    assert len(states) == 3
    assert all(state.shape == x.shape for state in states)


def test_windowed_temporal_masked_key_does_not_leak():
    x, coords, key_valid = make_inputs()
    key_valid[0, 1, 0] = False
    changed = x.clone()
    changed[0, 1, 0] += 100.0

    attention = TemporalAttention(HIDDEN, HEADS, window=2, dilation=1, shift=0)
    out = attention(x, coords, key_valid)
    out_changed = attention(changed, coords, key_valid)

    torch.testing.assert_close(
        out[key_valid], out_changed[key_valid], atol=1e-5, rtol=1e-4
    )


def test_qk_norm_preserves_rope_time_translation_invariance():
    x, coords, key_valid = make_inputs()
    shifted_coords = coords.clone()
    shifted_coords[..., 3] += 7.0

    attention = TemporalAttention(HIDDEN, HEADS, qk_norm=True)
    out = attention(x, coords, key_valid)
    out_shifted = attention(x, shifted_coords, key_valid)

    torch.testing.assert_close(out, out_shifted, atol=1e-5, rtol=1e-4)


def test_depthwise_conv_does_not_leak_masked_tokens():
    x, coords, key_valid = make_inputs()
    key_valid[0, 1, 0] = False
    changed = x.clone()
    changed[0, 1, 0] += 100.0

    block = TransformerBlock(
        "t",
        HIDDEN,
        HEADS,
        32,
        qk_norm=True,
        layer_scale_init=0.1,
        conv_kernel=3,
    )
    out = block(x, coords, key_valid)
    out_changed = block(changed, coords, key_valid)

    torch.testing.assert_close(
        out[key_valid], out_changed[key_valid], atol=1e-5, rtol=1e-4
    )


def test_hybrid_stack_temporal_dilations_index_only_t_layers():
    stack = HybridStack(
        ("t", "s", "f", "t", "s", "f"),
        HIDDEN,
        HEADS,
        32,
        temporal_window=2,
        temporal_dilations=(1, 2),
        temporal_shifts=(0, 1),
    )

    assert stack.layers[0].attn.dilation == 1
    assert stack.layers[0].attn.shift == 0
    assert stack.layers[3].attn.dilation == 2
    assert stack.layers[3].attn.shift == 1


def test_legendre_bias_zeros_out_zero_norm_coords():
    bias = LegendreBias(degree=4)
    with torch.no_grad():
        bias.weights.fill_(1.0)
    _, coords, _ = make_inputs()
    coords[:, :, -1, :3] = 0.0

    out = bias(coords)

    assert torch.all(out[:, :, -1, :] == 0.0)
    assert torch.all(out[:, :, :, -1] == 0.0)


@pytest.mark.parametrize("kind", ["h", "o"])
def test_temporal_ssm_blocks_shape_grad_and_no_masked_key_leakage(kind):
    block = TransformerBlock(
        kind, HIDDEN, HEADS, 32, qk_norm=True, layer_scale_init=0.1
    )
    x, coords, key_valid = make_inputs()
    key_valid[0, 1, 0] = False

    x_grad = x.clone().requires_grad_(True)
    out = block(x_grad, coords, key_valid)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x_grad.grad is not None
    assert torch.isfinite(x_grad.grad).all()

    # Key-only masking: mutating a masked token must not leak to visible tokens.
    changed = x.clone()
    changed[0, 1, 0] += 100.0
    out_clean = block(x, coords, key_valid)
    out_changed = block(changed, coords, key_valid)
    torch.testing.assert_close(
        out_clean[key_valid], out_changed[key_valid], atol=1e-5, rtol=1e-4
    )


def test_oscillatory_ssm_is_time_translation_invariant():
    from neobert.eeg.block import OscillatoryTemporalSSM

    ssm = OscillatoryTemporalSSM(HIDDEN, HEADS)
    x, coords, key_valid = make_inputs()
    shifted = coords.clone()
    shifted[..., 3] += 7.0

    torch.testing.assert_close(
        ssm(x, coords, key_valid),
        ssm(x, shifted, key_valid),
        atol=1e-5,
        rtol=1e-4,
    )


def test_temporal_ssms_stay_finite_when_all_masked():
    from neobert.eeg.block import HydraTemporalSSM, OscillatoryTemporalSSM

    x, coords, key_valid = make_inputs()
    key_valid.zero_()

    for ssm in (
        HydraTemporalSSM(HIDDEN, HEADS),
        OscillatoryTemporalSSM(HIDDEN, HEADS),
    ):
        out = ssm(x, coords, key_valid)
        assert torch.isfinite(out).all()


def test_all_masked_attention_outputs_strict_zero():
    x, coords, key_valid = make_inputs()
    key_valid.zero_()

    for module in (
        SpatialAttention(HIDDEN, HEADS),
        TemporalAttention(HIDDEN, HEADS),
        TemporalAttention(HIDDEN, HEADS, window=2),
        FullAttention(HIDDEN, HEADS),
        QueryUnification(HIDDEN, HEADS, num_queries=3),
    ):
        out = module(x, coords, key_valid)
        torch.testing.assert_close(out, torch.zeros_like(out))
