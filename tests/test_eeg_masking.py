"""Contract tests for GPU-side EEG masking and the mask schedule."""

import pytest
import torch

from neobert.eeg.masking import EEGMasker, MaskSchedule, build_mirror_index


def symmetric_coords():
    return torch.tensor(
        [
            [0.07, 0.03, 0.04, 0.0],
            [-0.07, 0.03, 0.04, 0.0],
            [0.07, -0.03, 0.04, 0.0],
            [-0.07, -0.03, 0.04, 0.0],
            [0.0, 0.08, 0.04, 0.0],
            [0.0, -0.08, 0.04, 0.0],
        ]
    )


def make_masker(**overrides):
    config = dict(
        span_choices=(2,),
        span_prob=0.0,
        channel_prob=1.0,
        bilateral_prob=0.0,
        spatial_prob=0.0,
    )
    config.update(overrides)
    masker = EEGMasker(**config)
    masker.set_coords(symmetric_coords())
    return masker


def test_mirror_index_is_a_symmetric_involution():
    mirror = build_mirror_index(symmetric_coords())
    assert mirror.tolist() == [1, 0, 3, 2, 4, 5]


def test_no_padded_token_is_ever_masked():
    masker = make_masker()
    valid = torch.ones(2, 6, 6, dtype=torch.bool)
    valid[:, :, 4:] = False

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    assert mask.shape == valid.shape
    assert not (mask & ~valid).any()


def test_channel_strategy_masks_whole_channels():
    masker = make_masker(span_prob=0.0, channel_prob=1.0)
    valid = torch.ones(4, 8, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    for channel in range(6):
        column = mask[:, :, channel]
        assert torch.equal(column, column[:, :1].expand_as(column))
    assert (~mask).any(dim=-1).all()


def test_span_strategy_masks_whole_time_blocks():
    masker = make_masker(span_prob=1.0, channel_prob=0.0)
    valid = torch.ones(4, 8, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.0, generator=torch.Generator().manual_seed(0)
    )

    for sample in range(4):
        pattern = mask[sample, :, 0]
        assert torch.equal(mask[sample], pattern[:, None].expand(8, 6))
    assert mask.any()


def test_bilateral_strategy_is_closed_under_the_mirror_map():
    masker = make_masker(span_prob=0.0, channel_prob=0.0, bilateral_prob=1.0)
    valid = torch.ones(4, 8, 6, dtype=torch.bool)
    mirror = build_mirror_index(symmetric_coords())

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    assert torch.equal(mask, mask[..., mirror])


def test_full_mask_keeps_one_visible_token_per_sample():
    masker = make_masker(span_prob=1.0, channel_prob=0.0)
    valid = torch.ones(2, 4, 4, dtype=torch.bool)

    mask = masker(
        valid, 1.0, 1.0, generator=torch.Generator().manual_seed(0)
    )

    assert (~mask).flatten(1).any(dim=1).all()


def test_masking_is_deterministic_for_a_seeded_generator():
    masker = make_masker(span_prob=0.5, channel_prob=0.5)
    valid = torch.ones(3, 8, 6, dtype=torch.bool)

    first = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(7)
    )
    second = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(7)
    )

    assert torch.equal(first, second)


def test_mask_schedule_high_then_cosine_decay():
    schedule = MaskSchedule(
        start_ratio=0.5,
        end_ratio=0.1,
        start_channel_ratio=0.4,
        end_channel_ratio=0.05,
        decay_start=0.7,
    )

    assert schedule.at(0, 100) == (0.5, 0.4)
    assert schedule.at(70, 100) == (0.5, 0.4)
    assert schedule.at(100, 100) == pytest.approx((0.1, 0.05))
    middle_ratio, middle_channel = schedule.at(85, 100)
    assert 0.1 < middle_ratio < 0.5
    assert 0.05 < middle_channel < 0.4
    assert schedule.at(0, None) == (0.5, 0.4)


def test_schedule_and_masker_validation():
    with pytest.raises(ValueError, match="decay_start"):
        MaskSchedule(decay_start=1.0)
    with pytest.raises(ValueError, match="start_ratio"):
        MaskSchedule(start_ratio=1.5)
    with pytest.raises(ValueError, match="span_choices"):
        EEGMasker(span_choices=())
    with pytest.raises(ValueError, match="probabilities"):
        EEGMasker(
            span_prob=0.0,
            channel_prob=0.0,
            bilateral_prob=0.0,
            spatial_prob=0.0,
        )

    masker = make_masker()
    with pytest.raises(ValueError, match="valid"):
        masker(torch.ones(2, 8), 0.5, 0.5)
    with pytest.raises(TypeError, match="boolean"):
        masker(torch.ones(2, 8, 6), 0.5, 0.5)
    with pytest.raises(ValueError, match="ratio"):
        masker(torch.ones(2, 8, 6, dtype=torch.bool), 1.5, 0.5)


def test_ratio_jitter_and_channel_consistent_mode():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        ratio_jitter=0.5,
        channel_consistent=True,
    )
    masker.set_coords(symmetric_coords())
    valid = torch.ones(2, 8, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    for sample in range(2):
        for time in range(8):
            assert mask[sample, time].all() or (~mask[sample, time]).all()
    assert 0.25 <= masker.last_ratio <= 0.75
    assert 0.25 <= masker.last_channel_ratio <= 0.75


def test_channel_context_keeps_requested_visible_electrodes():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        context_channels=2,
        whole_time_prob=0.0,
        extra_target_ratio=0.0,
    )
    valid = torch.ones(3, 8, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    assert mask.shape == valid.shape
    assert masker.last_reconstruct_mask is not None
    assert not (masker.last_reconstruct_mask & ~mask).any()
    assert (~mask).sum(dim=-1).eq(2).all()
    assert mask.any(dim=-1).all()
    assert masker.last_reconstruct_mask.sum().item() == 0


def test_channel_context_whole_windows_reconstruct_every_masked_channel():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        context_channels=2,
        whole_time_prob=1.0,
        extra_target_ratio=0.0,
    )
    valid = torch.ones(2, 6, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(3)
    )
    reconstruct = masker.last_reconstruct_mask

    assert reconstruct is not None
    assert not (reconstruct & ~mask).any()
    # The all-target guard leaves at least one context window per sample.
    assert (~mask).any()
    # Every fully-targeted window is fully reconstructed (EEGPT mask_y).
    whole = mask.all(dim=-1)
    assert whole.any()
    assert torch.equal(reconstruct[whole], mask[whole])


def test_channel_context_mask_is_seeded_and_validates_options():
    valid = torch.ones(2, 5, 7, dtype=torch.bool)
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        context_channels=3,
    )

    first = masker(valid, 0.5, 0.5, generator=torch.Generator().manual_seed(9))
    second = masker(valid, 0.5, 0.5, generator=torch.Generator().manual_seed(9))
    assert torch.equal(first, second)

    with pytest.raises(ValueError, match="context_channels"):
        EEGMasker(context_channels=-1)
    with pytest.raises(ValueError, match="whole_time_prob"):
        EEGMasker(whole_time_prob=1.5)
    with pytest.raises(ValueError, match="extra_target_ratio"):
        EEGMasker(extra_target_ratio=-0.1)


def test_channel_context_single_channel_keeps_a_visible_token():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=1.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        context_channels=1,
        whole_time_prob=0.0,
        extra_target_ratio=0.5,
    )
    valid = torch.ones(2, 4, 1, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    assert (~mask).flatten(1).any(dim=1).all()
    assert mask.any()


def test_spatial_strategy_masks_a_scalp_radius_block():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=0.0,
        channel_prob=0.0,
        bilateral_prob=0.0,
        spatial_prob=1.0,
        spatial_radius=0.08,
    )
    masker.set_coords(symmetric_coords())
    valid = torch.ones(3, 8, 6, dtype=torch.bool)

    mask = masker(
        valid, 0.5, 0.5, generator=torch.Generator().manual_seed(0)
    )

    assert mask.shape == valid.shape
    assert mask.any()
    assert (~mask).any()
    for sample in range(3):
        pattern = mask[sample, 0, :]
        assert torch.equal(mask[sample], pattern[None, :].expand(8, 6))


def test_per_sample_coords_support_mixed_montages():
    masker = EEGMasker(
        span_choices=(2,),
        span_prob=0.0,
        channel_prob=0.0,
        bilateral_prob=1.0,
        spatial_prob=0.0,
    )
    base = symmetric_coords()
    perm = torch.tensor([2, 3, 0, 1, 5, 4])
    coords = torch.stack([base, base[perm]], dim=0)[:, None, :, :].expand(
        2, 4, 6, 4
    )
    valid = torch.ones(2, 4, 6, dtype=torch.bool)

    mask = masker(
        valid,
        0.5,
        0.5,
        generator=torch.Generator().manual_seed(0),
        coords=coords,
    )

    mirror0 = build_mirror_index(base)
    mirror1 = build_mirror_index(base[perm])
    assert torch.equal(mask[0], mask[0, :, mirror0])
    assert torch.equal(mask[1], mask[1, :, mirror1])
