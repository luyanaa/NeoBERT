"""Head-level contract tests for the EEG backbone objective heads."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neobert.eeg.heads import (
    CFMHead,
    FFTMagnitudeHead,
    FourierFeatures,
    LatentPredictor,
    LinearProbe,
    PatchDecoder,
    Pooler,
    ProjectionHead,
    QuantileDecoder,
    SubjectAdversary,
    grad_reverse,
    make_patch_window,
    pinball_loss,
    vicreg_loss,
    weighted_reconstruction_loss,
)

HIDDEN = 64
PATCH = 32


def _tokens(batch=2, length=6, hidden=HIDDEN):
    torch.manual_seed(0)
    return torch.randn(batch, length, hidden)


def _mask(batch=2, length=6):
    base = torch.tensor(
        [[1, 0, 1, 1, 0, 1], [0, 1, 1, 1, 1, 0]], dtype=torch.bool
    )
    return base[:batch, :length]


def test_fourier_features_contract():
    encoder = FourierFeatures(64, num_axes=4, scales=(0.09, 0.09, 0.09, 1.0))
    coords = torch.randn(3, 4)
    out = encoder(coords)

    assert out.shape == (3, 64)
    assert out.abs().max() <= 1.0 + 1e-6
    assert torch.equal(out, encoder(coords))
    assert not torch.allclose(out[0], out[1])

    time_encoder = FourierFeatures(16, num_axes=1, scales=(1.0,))
    flow = torch.rand(5, 1)
    assert time_encoder(flow).shape == (5, 16)


def test_fourier_features_rejects_bad_axis_count():
    encoder = FourierFeatures(16, num_axes=4, scales=(1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="coordinate axes"):
        encoder(torch.randn(2, 3))


def test_latent_predictor_gather_and_permutation():
    head = LatentPredictor(HIDDEN, predictor_size=32)
    x = _tokens()
    mask = _mask()

    torch.testing.assert_close(
        head(x, mask), head(x)[mask], atol=1e-5, rtol=1e-4
    )

    perm = torch.randperm(x.shape[1])
    torch.testing.assert_close(
        head(x[:, perm]), head(x)[:, perm], atol=1e-5, rtol=1e-4
    )


def test_patch_decoder_gather_matches_masked_only_contract():
    head = PatchDecoder(HIDDEN, patch_len=PATCH)
    x = _tokens()
    mask = _mask()

    gathered = head(x, mask)
    full_then_gather = head(x)[mask]

    assert gathered.shape == (int(mask.sum()), PATCH)
    torch.testing.assert_close(gathered, full_then_gather, atol=1e-5, rtol=1e-4)


def test_cfm_forward_gather_and_sample():
    head = CFMHead(
        hidden_size=HIDDEN,
        patch_len=PATCH,
        coord_dim=64,
        flow_time_dim=16,
        flow_hidden=64,
    )
    x = _tokens()
    coords = torch.randn(2, 6, 4)
    x_t = torch.randn(2, 6, PATCH)
    mask = _mask()

    flow = torch.rand(2, 6)
    velocity = head(x, coords, x_t, flow)
    assert velocity.shape == (2, 6, PATCH)
    torch.testing.assert_close(
        head(x, coords, x_t, flow, mask),
        velocity[mask],
        atol=1e-5,
        rtol=1e-4,
    )

    # Per-sample and scalar flow times must broadcast.
    assert head(x, coords, x_t, torch.rand(2)).shape == (2, 6, PATCH)
    assert head(x, coords, x_t, torch.tensor(0.5)).shape == (2, 6, PATCH)

    sample = head.sample(x, coords, steps=4)
    assert sample.shape == (2, 6, PATCH)
    assert torch.isfinite(sample).all()

    with pytest.raises(ValueError, match="steps"):
        head.sample(x, coords, steps=0)


def test_projection_head_keeps_final_layer_norm():
    head = ProjectionHead(HIDDEN, projection_size=16)
    out = head(torch.randn(4, HIDDEN))

    assert out.shape == (4, 16)
    assert isinstance(head.net[-1], nn.LayerNorm)


def test_pooler_masked_mean_is_padding_and_permutation_invariant():
    head = Pooler(HIDDEN)
    x = torch.randn(2, 5, HIDDEN)
    valid = torch.tensor(
        [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool
    )
    pooled = head(x, valid)

    padded = torch.cat([x, torch.zeros(2, 3, HIDDEN)], dim=1)
    padded_valid = torch.cat(
        [valid, torch.zeros(2, 3, dtype=torch.bool)], dim=1
    )
    torch.testing.assert_close(
        pooled, head(padded, padded_valid), atol=1e-6, rtol=1e-6
    )

    perm = torch.randperm(5)
    torch.testing.assert_close(
        pooled, head(x[:, perm], valid[:, perm]), atol=1e-6, rtol=1e-6
    )


def test_pooler_all_invalid_is_finite():
    head = Pooler(HIDDEN)
    out = head(torch.randn(1, 5, HIDDEN), torch.zeros(1, 5, dtype=torch.bool))
    assert out.shape == (1, HIDDEN)
    assert torch.isfinite(out).all()


def test_subject_adversary_reverses_gradient_sign():
    torch.manual_seed(0)
    head = SubjectAdversary(16, num_subjects=3).eval()
    x = torch.randn(4, 16)
    target = torch.tensor([0, 1, 2, 0])

    def grads(alpha):
        x_ = x.clone().requires_grad_()
        loss = F.cross_entropy(head(x_, alpha), target)
        (grad,) = torch.autograd.grad(loss, x_)
        return grad

    positive = grads(1.0)
    negative = grads(-1.0)
    zero = grads(0.0)

    torch.testing.assert_close(positive, -negative, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(zero) == 0


def test_subject_adversary_parameters_receive_gradient():
    head = SubjectAdversary(16, num_subjects=3).eval()
    x = torch.randn(4, 16, requires_grad=True)
    head(x, alpha=1.0).sum().backward()

    assert head.classifier[0].weight.grad is not None
    assert torch.count_nonzero(head.classifier[0].weight.grad) > 0


def test_grad_reverse_is_identity_forward():
    x = torch.randn(3, 4)
    torch.testing.assert_close(grad_reverse(x, alpha=0.5), x)


def test_head_parameter_budget_at_anchor_size():
    predictors = [LatentPredictor(448, 256) for _ in range(3)]
    cfm = CFMHead(448)
    decoder = PatchDecoder(448)
    projection = ProjectionHead(448)
    subject = SubjectAdversary(448)
    pooler = Pooler(448)

    def count(module):
        return sum(p.numel() for p in module.parameters())

    predictor_params = sum(count(p) for p in predictors)
    default_total = predictor_params + count(cfm)

    assert 0.67e6 < predictor_params < 0.72e6
    assert 0.53e6 < count(cfm) < 0.60e6
    assert 1.22e6 < default_total < 1.30e6
    assert 0.41e6 < count(decoder) < 0.46e6
    assert 0.30e6 < count(projection) < 0.34e6
    assert 0.11e6 < count(subject) < 0.14e6
    assert 0.19e6 < count(pooler) < 0.21e6


def test_vicreg_is_fp32_safe_and_handles_degenerate_batch():
    x = torch.randn(64, 32, dtype=torch.float16, requires_grad=True)
    out = vicreg_loss(x)

    assert set(out) == {"loss", "var", "cov"}
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    tokens = torch.randn(3, 4, 8)
    torch.testing.assert_close(
        vicreg_loss(tokens)["loss"],
        vicreg_loss(tokens.reshape(-1, 8))["loss"],
        atol=1e-6,
        rtol=1e-6,
    )

    single = torch.randn(1, 8, requires_grad=True)
    degenerate = vicreg_loss(single)
    assert degenerate["loss"].item() == 0.0
    degenerate["loss"].backward()
    assert torch.count_nonzero(single.grad) == 0


def test_linear_probe_contract():
    head = LinearProbe(HIDDEN, num_classes=5)
    out = head(torch.randn(3, HIDDEN))
    assert out.shape == (3, 5)
    assert sum(p.numel() for p in head.parameters()) == HIDDEN * 5 + 5


def test_mask_must_be_boolean():
    head = PatchDecoder(HIDDEN)
    with pytest.raises(TypeError, match="boolean"):
        head(_tokens(), _mask().to(torch.int8))


def test_single_token_sequence():
    head = PatchDecoder(HIDDEN)
    x = torch.randn(2, 1, HIDDEN)
    mask = torch.ones(2, 1, dtype=torch.bool)
    assert head(x, mask).shape == (2, PATCH)


def test_patch_window_and_content_aware_loss():
    window = make_patch_window(4, "triangular")
    assert window.shape == (1, 4)
    assert window.mean().item() == pytest.approx(1.0)
    assert window[0, 0] < window[0, 1]
    assert torch.equal(
        make_patch_window(4, "rectangular"), torch.ones(1, 4)
    )

    error = torch.ones(2, 4)
    target = torch.zeros(2, 4)
    target[0, 1] = 5.0
    base = weighted_reconstruction_loss(error, target, window)
    aware = weighted_reconstruction_loss(
        error, target, window, content_alpha=1.0, threshold=1.0
    )
    assert aware > base


def test_quantile_decoder_and_pinball_loss():
    decoder = QuantileDecoder(HIDDEN, patch_len=4, num_quantiles=5)
    hidden = torch.randn(3, 6, HIDDEN)
    mask = torch.tensor(
        [[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0]],
        dtype=torch.bool,
    )

    prediction = decoder(hidden, mask)
    assert prediction.shape == (int(mask.sum()), 4, 5)

    target = torch.randn(int(mask.sum()), 4)
    quantiles = torch.linspace(0.1, 0.9, 5)
    loss = pinball_loss(prediction, target, quantiles, reduction="none")
    assert loss.shape == target.shape
    assert torch.isfinite(loss).all()

    perfect = target.unsqueeze(-1).expand(-1, -1, 5)
    assert pinball_loss(perfect, target, quantiles).abs().max() < 1e-6


def test_fft_magnitude_head():
    head = FFTMagnitudeHead(HIDDEN, patch_len=8)
    hidden = torch.randn(2, 5, HIDDEN)
    mask = torch.tensor(
        [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], dtype=torch.bool
    )

    out = head(hidden, mask)

    assert out.shape == (int(mask.sum()), 5)
