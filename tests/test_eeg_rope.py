"""Contract tests for continuous-coordinate RoPE."""

import pytest
import torch

from neobert.eeg.rope import AxisRoPE, apply_rotary


def test_axis_split_for_spatial_rope():
    rope = AxisRoPE(64, axes=(0, 1, 2))
    counts = torch.bincount(rope.axis_ids, minlength=4)

    assert rope.pairs == 32
    assert counts.tolist() == [11, 11, 10, 0]


def test_time_rope_ignores_spatial_axes():
    rope = AxisRoPE(16, axes=(3,))
    first = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    second = torch.tensor([[5.0, -3.0, 2.0, 1.0]])

    cos_first, sin_first = rope(first)
    cos_second, sin_second = rope(second)

    torch.testing.assert_close(cos_first, cos_second)
    torch.testing.assert_close(sin_first, sin_second)


def test_apply_rotary_preserves_norm_and_shape():
    torch.manual_seed(0)
    rope = AxisRoPE(16, axes=(0, 1, 2))
    coords = torch.randn(2, 5, 4)
    x = torch.randn(2, 5, 3, 16)

    cos, sin = rope(coords)
    rotated = apply_rotary(x, cos[:, :, None, :], sin[:, :, None, :])

    assert rotated.shape == x.shape
    torch.testing.assert_close(
        rotated.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5
    )


def _dot_products(q, k, coords_q, coords_k, rope):
    cos_q, sin_q = rope(coords_q)
    cos_k, sin_k = rope(coords_k)
    q_rot = apply_rotary(q, cos_q[:, :, None, :], sin_q[:, :, None, :])
    k_rot = apply_rotary(k, cos_k[:, :, None, :], sin_k[:, :, None, :])
    return (q_rot * k_rot).sum(dim=-1)


def test_rope_dot_product_is_translation_invariant():
    torch.manual_seed(0)
    rope = AxisRoPE(16, axes=(0, 1, 2))
    q = torch.randn(2, 5, 3, 16)
    k = torch.randn(2, 5, 3, 16)
    # Head-scale coordinates: fp32 trig at metre-scale inputs is the accuracy
    # floor, not a property of the rotation.
    coords = torch.randn(2, 5, 4) * 0.09
    coords[..., 3] = torch.rand(2, 5) * 5.0
    shift = torch.tensor([0.01, -0.005, 0.003, 0.5])
    delta = torch.tensor([0.004, 0.002, -0.003, 0.2])

    base = _dot_products(q, k, coords, coords + delta, rope)
    shifted = _dot_products(
        q, k, coords + shift, coords + shift + delta, rope
    )

    torch.testing.assert_close(base, shifted, atol=1e-4, rtol=1e-4)


def test_rope_dot_product_depends_on_relative_coordinates():
    torch.manual_seed(0)
    rope = AxisRoPE(16, axes=(0, 1, 2))
    q = torch.randn(2, 5, 3, 16)
    k = torch.randn(2, 5, 3, 16)
    coords = torch.randn(2, 5, 4) * 0.09
    coords[..., 3] = torch.rand(2, 5) * 5.0

    base = _dot_products(q, k, coords, coords, rope)
    displaced = _dot_products(
        q, k, coords, coords + torch.tensor([0.02, 0.0, 0.0, 0.0]), rope
    )

    assert not torch.allclose(base, displaced, atol=1e-4)


def test_rope_rejects_bad_shapes():
    with pytest.raises(ValueError, match="head_dim"):
        AxisRoPE(15)
    with pytest.raises(ValueError, match="axes"):
        AxisRoPE(16, axes=())
    with pytest.raises(ValueError, match="coord_scale"):
        AxisRoPE(16, coord_scale=(1.0, 1.0))

    rope = AxisRoPE(16)
    with pytest.raises(ValueError, match="4 columns"):
        rope(torch.randn(2, 3))
    with pytest.raises(ValueError, match="half"):
        apply_rotary(
            torch.randn(2, 5, 16), torch.randn(2, 5, 4), torch.randn(2, 5, 4)
        )
