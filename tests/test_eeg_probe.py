"""Contract tests for constrained probes and LOSO evaluation."""

import torch
from torch import nn

from neobert.eeg.probe import (
    ConstrainedLinear,
    EEGProbe,
    extract_features,
    loso_probe,
    pool_features,
)


def test_constrained_linear_bounds_row_norms():
    layer = ConstrainedLinear(4, 3, max_norm=0.5)
    with torch.no_grad():
        layer.weight.mul_(100.0)

    layer.constrain()
    norms = layer.weight.norm(dim=1)
    assert (norms <= 0.5 + 1e-6).all()
    assert layer(torch.randn(2, 4)).shape == (2, 3)


def test_pool_features_respects_padding():
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [100.0, 0.0]],
            [[2.0, 4.0], [4.0, 4.0], [6.0, 4.0]],
        ]
    )
    valid = torch.tensor(
        [[True, True, False], [True, True, False]]
    )

    pooled = pool_features(hidden, valid)

    torch.testing.assert_close(pooled, torch.tensor([[2.0, 0.0], [3.0, 4.0]]))


def test_loso_probe_returns_per_subject_and_aggregate_metrics():
    torch.manual_seed(0)
    features = torch.randn(60, 16)
    labels = torch.arange(3).repeat(20)
    subjects = torch.arange(3).repeat_interleave(20)

    result = loso_probe(
        features,
        labels,
        subjects,
        epochs=5,
        hidden=8,
        batch_size=16,
        seed=1,
    )

    assert result["num_subjects"] == 3
    assert len(result["per_subject"]) == 3
    assert set(result["mean"]) == {
        "accuracy",
        "balanced_accuracy",
        "kappa",
        "macro_f1",
    }
    for row in result["per_subject"]:
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["balanced_accuracy"] <= 1.0
        assert torch.isfinite(torch.tensor(row["kappa"]))
        assert torch.isfinite(torch.tensor(row["macro_f1"]))


class DummyFeatureTrunk(nn.Module):
    def __init__(self, hidden=6):
        super().__init__()
        self.hidden = hidden
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        state = tokens.mean(dim=-1, keepdim=True).expand(-1, -1, self.hidden)
        return (state + self.anchor,)


def test_extract_features_pools_frozen_trunk_outputs():
    trunk = DummyFeatureTrunk()
    batches = [
        {
            "patches": torch.randn(2, 3, 4, 8),
            "coords": torch.randn(2, 3, 4, 4),
            "valid": torch.ones(2, 3, 4, dtype=torch.bool),
            "labels": torch.tensor([0, 1]),
            "subjects": torch.tensor([0, 0]),
        },
        {
            "patches": torch.randn(1, 3, 4, 8),
            "coords": torch.randn(1, 3, 4, 4),
            "valid": torch.ones(1, 3, 4, dtype=torch.bool),
            "labels": torch.tensor([2]),
            "subjects": torch.tensor([1]),
        },
    ]

    features, labels, subjects = extract_features(trunk, batches)

    assert features.shape == (3, 6)
    assert torch.equal(labels, torch.tensor([0, 1, 2]))
    assert torch.equal(subjects, torch.tensor([0, 0, 1]))


class DummyMultiLayerTrunk(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.hidden = hidden
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, tokens, coords, mask=None, valid=None, grid=None):
        base = tokens.mean(dim=-1, keepdim=True).expand(-1, -1, self.hidden)
        return (base + self.anchor, 2.0 * base + self.anchor, 3.0 * base + self.anchor)


def test_extract_features_multilayer_concat_and_attentive_probe_loso():
    from neobert.eeg.probe import (
        AttentiveProbe,
        extract_token_features,
        loso_attentive_probe,
    )

    trunk = DummyMultiLayerTrunk(hidden=8)
    batches = [
        {
            "patches": torch.randn(4, 2, 3, 8),
            "coords": torch.randn(4, 2, 3, 4),
            "valid": torch.ones(4, 2, 3, dtype=torch.bool),
            "labels": torch.tensor([0, 1, 0, 1]),
            "subjects": torch.tensor([0, 0, 0, 0]),
        },
        {
            "patches": torch.randn(4, 2, 4, 8),
            "coords": torch.randn(4, 2, 4, 4),
            "valid": torch.ones(4, 2, 4, dtype=torch.bool),
            "labels": torch.tensor([0, 1, 0, 1]),
            "subjects": torch.tensor([1, 1, 1, 1]),
        },
    ]

    pooled, _, _ = extract_features(trunk, batches, layers=(-2, -1))
    assert pooled.shape == (8, 16)

    tokens, valid, labels, subjects = extract_token_features(
        trunk, batches, layers=(-2, -1)
    )
    assert tokens.shape == (8, 8, 16)
    assert valid.shape == (8, 8)
    assert valid[:4, 6:].sum() == 0

    probe = AttentiveProbe(hidden_size=16, num_classes=2, num_queries=2, num_heads=4)
    logits = probe(tokens, valid)
    assert logits.shape == (8, 2)

    result = loso_attentive_probe(
        tokens,
        labels,
        subjects,
        valid=valid,
        num_queries=2,
        num_heads=4,
        hidden=8,
        epochs=3,
        batch_size=4,
        seed=0,
    )
    assert result["num_subjects"] == 2
    assert set(result["mean"]) == {
        "accuracy",
        "balanced_accuracy",
        "kappa",
        "macro_f1",
    }
