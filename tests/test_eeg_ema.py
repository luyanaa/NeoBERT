"""Contract tests for the fp32 EMA target encoder."""

import math

import pytest
import torch
from torch import nn

from neobert.eeg.ema import EMATarget


class Tiny(nn.Module):
    def __init__(self, weight: float = 0.5, bias: float = 0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(weight)]))
        self.bias = nn.Parameter(torch.tensor([float(bias)]))

    def forward(self, x):
        return x * self.weight + self.bias


def test_target_moves_below_one_fp16_ulp():
    online = Tiny(0.5)
    target = EMATarget(online, momentum=0.999)
    assert target.module.weight.dtype == torch.float32

    with torch.no_grad():
        online.weight.fill_(0.5005)
    target.update(online)

    moved = (target.module.weight - 0.5).abs().item()
    assert 0.0 < moved < 1e-5


def test_fp16_online_still_updates_fp32_target():
    online = Tiny(0.5).half()
    target = EMATarget(online, momentum=0.999)
    assert target.module.weight.dtype == torch.float32

    with torch.no_grad():
        online.weight.fill_(0.5005)
    target.update(online)

    value = target.module.weight.item()
    assert value != 0.5
    assert abs(value - 0.5) < 1e-5


def test_momentum_schedule():
    target = EMATarget(Tiny(), momentum=0.999, final_momentum=0.9999)

    assert target.momentum_at(0, 100) == pytest.approx(0.999)
    assert target.momentum_at(50, 100) == pytest.approx(0.99945)
    assert target.momentum_at(100, 100) == pytest.approx(0.9999)
    assert target.momentum_at(50, None) == pytest.approx(0.999)
    assert target.momentum_at(500, 100) == pytest.approx(0.9999)


def test_update_returns_the_scheduled_momentum():
    target = EMATarget(Tiny(), momentum=0.999, final_momentum=0.9999)
    momentum = target.update(Tiny(), step=10, total_steps=100)

    expected = 0.999 + 0.0009 * 0.5 * (1.0 - math.cos(math.pi * 0.1))
    assert momentum == pytest.approx(expected)


def test_forward_is_eval_and_grad_free():
    target = EMATarget(Tiny(0.7, 0.1), momentum=0.999)
    target.train()

    assert not target.training
    assert not target.module.training

    x = torch.randn(2, 1, requires_grad=True)
    out = target(x)
    assert out.shape == (2, 1)
    assert not out.requires_grad


def test_state_dict_round_trip():
    source = EMATarget(Tiny(0.7, 0.2), momentum=0.999)
    clone = EMATarget(Tiny(0.0, 0.0), momentum=0.999)
    clone.load_state_dict(source.state_dict())

    torch.testing.assert_close(clone.module.weight, source.module.weight)
    torch.testing.assert_close(clone.module.bias, source.module.bias)


def test_update_from_explicit_params():
    target = EMATarget(Tiny(0.5, 0.0), momentum=0.5)
    target.update(params=[torch.tensor([0.9]), torch.tensor([0.4])])

    assert target.module.weight.item() == pytest.approx(0.7)
    assert target.module.bias.item() == pytest.approx(0.2)


def test_update_source_validation():
    target = EMATarget(Tiny(), momentum=0.999)

    with pytest.raises(ValueError, match="exactly one"):
        target.update()
    with pytest.raises(ValueError, match="exactly one"):
        target.update(online=Tiny(), params=[torch.zeros(1), torch.zeros(1)])
    with pytest.raises(ValueError, match="parameters"):
        target.update(params=[torch.zeros(1)])


def test_momentum_extremes():
    frozen = EMATarget(Tiny(0.5), momentum=1.0)
    frozen.update(Tiny(0.9))
    assert frozen.module.weight.item() == pytest.approx(0.5)

    replace = EMATarget(Tiny(0.5), momentum=0.0)
    replace.update(Tiny(0.9))
    assert replace.module.weight.item() == pytest.approx(0.9)


def test_invalid_momentum_rejected():
    with pytest.raises(ValueError, match="momentum"):
        EMATarget(Tiny(), momentum=1.1)
    with pytest.raises(ValueError, match="final_momentum"):
        EMATarget(Tiny(), momentum=0.99, final_momentum=0.9)


def test_linear_momentum_schedule_matches_eegpt():
    target = EMATarget(
        Tiny(), momentum=0.996, final_momentum=1.0, schedule="linear"
    )

    assert target.momentum_at(0, 100) == pytest.approx(0.996)
    assert target.momentum_at(50, 100) == pytest.approx(0.998)
    assert target.momentum_at(100, 100) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="schedule"):
        EMATarget(Tiny(), schedule="exponential")


def test_ema_target_resists_half_and_bfloat16_casts():
    target = EMATarget(Tiny(0.5, 0.1), momentum=0.999)
    target.half()
    assert target.module.weight.dtype == torch.float32
    assert target.module.bias.dtype == torch.float32

    target.bfloat16()
    assert target.module.weight.dtype == torch.float32

    target.to(dtype=torch.float16)
    assert target.module.weight.dtype == torch.float32


def test_ema_preserves_sub_fp16_mantissa_bits_across_half_cast():
    exact = 0.50000125
    target = EMATarget(Tiny(exact, 0.0), momentum=0.999)
    before = target.module.weight.detach().clone()

    target.half()
    target.bfloat16()

    assert torch.equal(target.module.weight, before)
