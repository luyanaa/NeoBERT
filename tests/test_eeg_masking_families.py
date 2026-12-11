"""Mask-family statistics: every configured strategy must actually fire.

Guards the silent failure where ``channel_consistent=True`` short-circuits the
strategy sampler and a "80% time-block + 20% spatial" arm degenerates into pure
time blocks (A11 in the EEGMMIDB sweep).
"""

from __future__ import annotations

import torch

from neobert.eeg.masking import EEGMasker


def _family_counts(masker: EEGMasker, batches: int, batch_size: int = 100):
    counts = {0: 0, 1: 0, 2: 0, 3: 0, None: 0}
    generator = torch.Generator().manual_seed(0)
    for _ in range(batches):
        valid = torch.ones(batch_size, 30, 64, dtype=torch.bool)
        masker(valid, 0.5, 0.4, generator=generator)
        choice = masker.last_choice
        if choice is None:
            counts[None] += batch_size
            continue
        for value in choice.tolist():
            counts[int(value)] += 1
    return counts


def test_mixed_recipe_samples_each_family_at_configured_rate():
    masker = EEGMasker(
        span_choices=(3, 4, 5),
        span_prob=0.8,
        channel_prob=0.0,
        bilateral_prob=0.0,
        spatial_prob=0.2,
        spatial_radius=0.09,
        channel_consistent=False,
    )
    counts = _family_counts(masker, batches=10, batch_size=100)  # 1000 masks
    total = sum(counts.values())
    assert total == 1000
    span_rate = counts[0] / total
    spatial_rate = counts[3] / total
    assert 0.74 <= span_rate <= 0.86, span_rate
    assert 0.14 <= spatial_rate <= 0.26, spatial_rate
    assert counts[1] == 0 and counts[2] == 0


def test_channel_consistent_short_circuits_the_sampler():
    """Documents the trap: channel_consistent=True ignores the probabilities."""
    masker = EEGMasker(
        span_choices=(3, 4, 5),
        span_prob=0.5,
        channel_prob=0.3,
        bilateral_prob=0.1,
        spatial_prob=0.1,
        channel_consistent=True,
    )
    valid = torch.ones(64, 30, 64, dtype=torch.bool)
    masker(valid, 0.5, 0.4, generator=torch.Generator().manual_seed(0))
    assert masker.last_choice is None
    # every masked time index is masked in all channels
    mask = masker(valid, 0.5, 0.4, generator=torch.Generator().manual_seed(1))
    per_time, fully = mask.any(-1), mask.all(-1)
    assert int((per_time & ~fully).sum()) == 0


def test_exact_coverage_hits_the_budget():
    masker = EEGMasker(
        span_choices=(3, 4, 5),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        spatial_prob=0.0,
        channel_consistent=True,
        exact_coverage=True,
    )
    generator = torch.Generator().manual_seed(0)
    valid = torch.ones(32, 30, 64, dtype=torch.bool)
    mask = masker(valid, 0.5, 0.4, generator=generator)
    ratio = float(mask.float().mean())
    assert 0.45 <= ratio <= 0.55, ratio
