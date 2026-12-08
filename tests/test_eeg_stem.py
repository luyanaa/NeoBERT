"""Contract tests for the patch stem and SPD whitening."""

import pytest
import torch

from neobert.eeg.stem import PatchStem, SPDWhitening


def test_patch_stem_shape():
    stem = PatchStem(patch_len=8, hidden_size=16)
    tokens = torch.randn(2, 6, 8)

    assert stem(tokens).shape == (2, 6, 16)


def test_spd_identity_at_initialisation():
    whitening = SPDWhitening(residual=True)
    x = torch.randn(1, 2, 8, 16)

    torch.testing.assert_close(whitening(x, (2, 8)), x)


def test_spd_whitens_channel_covariance():
    torch.manual_seed(0)
    whitening = SPDWhitening(eps=1e-5, residual=False)
    x = torch.randn(1, 1, 8, 64)

    y = whitening(x, (1, 8))
    covariance = y[0, 0] @ y[0, 0].transpose(0, 1) / 64

    torch.testing.assert_close(
        covariance, torch.eye(8), atol=1e-3, rtol=1e-3
    )


def test_spd_single_channel_is_identity():
    whitening = SPDWhitening(residual=False)
    x = torch.randn(1, 1, 1, 8)

    torch.testing.assert_close(whitening(x, (1, 1)), x)


def test_spd_requires_grid_in_stem():
    stem = PatchStem(patch_len=8, hidden_size=16, use_spd=True)

    with pytest.raises(ValueError, match="grid"):
        stem(torch.randn(2, 6, 8))


def test_stem_variable_channels():
    stem = PatchStem(patch_len=8, hidden_size=16, use_spd=True)

    for channels in (1, 3, 8):
        tokens = torch.randn(2, 2 * channels, 8)
        assert stem(tokens, grid=(2, channels)).shape == (2, 2 * channels, 16)


def test_stem_rejects_bad_patch_length():
    stem = PatchStem(patch_len=8, hidden_size=16)

    with pytest.raises(ValueError, match="patch_len"):
        stem(torch.randn(2, 6, 4))


def test_patch_norm_removes_per_patch_gain_and_offset():
    stem = PatchStem(patch_len=8, hidden_size=16, patch_norm=True)
    tokens = torch.randn(2, 5, 8)

    baseline = stem(tokens)
    transformed = stem(tokens * 10.0 + 3.0)

    torch.testing.assert_close(baseline, transformed, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("stem_type", ["multiscale", "spectral", "hybrid"])
def test_patch_stem_variants_shape_grad_and_token_isolation(stem_type):
    stem = PatchStem(patch_len=16, hidden_size=24, stem_type=stem_type)
    tokens = torch.randn(2, 6, 16, requires_grad=True)

    out = stem(tokens)
    assert out.shape == (2, 6, 24)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()

    # Token-wise isolation: mutating token 0 must not affect tokens 1..5.
    with torch.no_grad():
        altered = tokens.detach().clone()
        altered[:, 0] += 50.0
        torch.testing.assert_close(stem(altered)[:, 1:], stem(tokens.detach())[:, 1:])


def test_patch_stem_rejects_invalid_stem_type():
    with pytest.raises(ValueError, match="stem_type"):
        PatchStem(patch_len=8, hidden_size=16, stem_type="invalid")
