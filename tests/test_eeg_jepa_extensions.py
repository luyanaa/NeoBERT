"""Unit tests for EEG-X, NeuroAtlas, and CleanJepa/LeWM extensions."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neobert.eeg.benchmark import (
    brain_age_metrics,
    count_parameter_budget,
    event_sens_at_fa_auc,
    lodo_splits,
    make_random_init_reference,
    normalized_balanced_accuracy,
)
from neobert.eeg.heads import DiCTTransform, dict_loss, sigreg_loss
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.objectives import EEGBatch, EEGPretrainObjective


def _tiny_model() -> EEGNeoBERT:
    cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=16,
        layer_types=("t", "s"),
        qk_norm=True,
    )
    return EEGNeoBERT(cfg)


def test_temporally_centered_sigreg_penalizes_collapse_not_cluster_shift():
    torch.manual_seed(0)
    # Standard isotropic Gaussian residuals should have small SIGReg loss.
    iso = torch.randn(4, 16, 4, 32)
    loss_iso = sigreg_loss(iso, temporally_centered=True, num_slices=64)

    # Collapsed constant features should have much larger SIGReg loss.
    collapsed = torch.ones(4, 16, 4, 32) * 0.5
    loss_collapsed = sigreg_loss(collapsed, temporally_centered=True, num_slices=64)
    assert loss_collapsed > loss_iso * 3.0

    # Adding a large per-series cluster offset should NOT inflate temporally centered SIGReg.
    offsets = torch.randn(4, 1, 4, 32) * 20.0
    loss_shifted_tc = sigreg_loss(iso + offsets, temporally_centered=True, num_slices=64)
    loss_shifted_raw = sigreg_loss(iso + offsets, temporally_centered=False, num_slices=64)
    assert abs(float(loss_shifted_tc) - float(loss_iso)) < 0.15
    assert loss_shifted_raw > loss_shifted_tc * 2.0


def test_dict_transform_is_parameter_free_and_differentiable():
    transform = DiCTTransform(num_groups=4, kernels_per_group=4, kernel_size=5, dilations=(1, 2))
    assert sum(p.numel() for p in transform.parameters()) == 0

    pred = torch.randn(8, 16, requires_grad=True)
    target = torch.randn(8, 16)
    loss = dict_loss(pred, target, transform)
    assert loss.ndim == 0 and float(loss) > 0.0
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(dict_loss(target, target, transform)) == pytest.approx(0.0, abs=1e-7)


def test_denoising_jepa_sigreg_and_dict_in_objective():
    torch.manual_seed(1)
    trunk = _tiny_model()
    obj = EEGPretrainObjective(
        trunk,
        hidden_size=32,
        depths=(1, 2),
        patch_len=16,
        predictor_size=16,
        vicreg_weight=0.0,
        sigreg_weight=0.1,
        sigreg_temporally_centered=True,
        online_noise_sd=0.2,
        use_dict=True,
        dict_weight=0.1,
        dict_num_groups=4,
        dict_kernels_per_group=4,
        dict_kernel_size=5,
        dict_dilations=(1, 2),
    )

    B, T, C, P = 2, 4, 4, 16
    clean = torch.randn(B, T, C, P)
    noisy = clean + 0.5 * torch.randn_like(clean)
    coords = torch.randn(B, T, C, 4) * 0.05
    mask = torch.zeros(B, T, C, dtype=torch.bool)
    mask[:, 1:3, :] = True
    valid = torch.ones(B, T, C, dtype=torch.bool)

    batch = EEGBatch(
        patches=noisy,
        target_patches=clean,
        coords=coords,
        mask=mask,
        valid=valid,
    )
    out = obj(batch, step=0)
    assert float(out["sigreg_loss"]) > 0.0
    assert float(out["dict_loss"]) > 0.0
    assert float(out["mae_loss"]) == 0.0
    out["loss"].backward()
    assert any(p.grad is not None for p in trunk.parameters())


def test_benchmark_parameter_budget_random_init_lodo_and_clinical_metrics():
    model = _tiny_model()
    budget = count_parameter_budget(model)
    assert budget["encoder_params"] > 0
    assert budget["input_proj_params"] > 0
    assert budget["encoder_params"] + budget["input_proj_params"] == budget["total_params"]

    ref = make_random_init_reference(model, seed=123)
    assert not any(p.requires_grad for p in ref.parameters())
    assert not ref.training

    splits = lodo_splits(["ds_a", "ds_a", "ds_b", "ds_b", "ds_c"])
    assert [name for name, _, _ in splits] == ["ds_a", "ds_b", "ds_c"]
    for _, tr, te in splits:
        assert len(set(tr.tolist()) & set(te.tolist())) == 0

    assert normalized_balanced_accuracy([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert normalized_balanced_accuracy([0, 0, 1, 1], [0, 0, 0, 0]) == pytest.approx(0.0)

    age = brain_age_metrics([30.0, 30.0, 50.0, 50.0], [32.0, 28.0, 52.0, 48.0], ["s1", "s1", "s2", "s2"])
    assert age["mae"] == pytest.approx(2.0)
    assert age["subject_mae"] == pytest.approx(0.0)

    # Perfect seizure detection with zero false alarms should yield AUC == 1.0.
    scores = [0.1, 0.9, 0.95, 0.1, 0.05]
    starts = [0.0, 10.0, 20.0, 30.0, 40.0]
    ends = [10.0, 20.0, 30.0, 40.0, 50.0]
    auc = event_sens_at_fa_auc(
        window_scores=scores,
        window_starts_sec=starts,
        window_ends_sec=ends,
        events_sec=[(12.0, 25.0)],
        duration_hours=1.0,
        max_fa_per_hour=5.0,
    )
    assert auc == pytest.approx(1.0)


def test_15s_0p5s_configs_and_rope_wavelength_propagation():
    import math
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[1]
    pretrain_cfg = yaml.safe_load((root / "conf" / "eeg_pretraining.yaml").read_text())
    sources_cfg = yaml.safe_load((root / "conf" / "eeg_sources.yaml").read_text())

    # Geometry consistency between preprocessing/sharding and pretraining configs.
    corpus_cfg = sources_cfg["corpus"]
    win_sec = float(corpus_cfg["preprocess"]["window_seconds"])
    assert win_sec == pytest.approx(15.0)
    assert float(corpus_cfg["preprocess"]["window_stride_seconds"]) == pytest.approx(15.0)
    assert float(corpus_cfg["constraints"]["min_record_seconds"]) == pytest.approx(15.0)

    sfreq = float(corpus_cfg["preprocess"]["target_sfreq"])
    patch_len = int(pretrain_cfg["model"]["patch_len"])
    assert patch_len == 128
    assert int(pretrain_cfg["data"]["patch_samples"]) == patch_len
    assert int(pretrain_cfg["data"]["patch_stride"]) == patch_len
    assert int(round(win_sec * sfreq)) // patch_len == 30

    min_wl = float(pretrain_cfg["model"]["rope_min_wavelength"])
    max_wl = float(pretrain_cfg["model"]["rope_max_wavelength"])
    assert min_wl == pytest.approx(0.25)
    assert max_wl == pytest.approx(32.0)
    assert max_wl >= 2.0 * win_sec

    # Locked recipe (EEGMMIDB hard-mask ablation): full-channel time blocks only.
    masking = pretrain_cfg["masking"]
    assert list(masking["span_choices"]) == [3, 4, 5]
    assert float(masking["span_prob"]) == pytest.approx(1.0)
    assert float(masking["channel_prob"]) == 0.0
    assert float(masking["bilateral_prob"]) == 0.0
    assert float(masking["spatial_prob"]) == 0.0
    assert pretrain_cfg["model"]["stem_type"] == "hybrid"
    objective = pretrain_cfg["objective"]
    assert float(objective["sigreg_weight"]) == pytest.approx(0.05)
    assert objective["sigreg_temporally_centered"] is True
    assert float(pretrain_cfg["data"]["max_hours_per_subject"]) == pytest.approx(2.0)
    assert 0.0 < float(pretrain_cfg["data"]["subject_alpha"]) < 1.0

    # Wavelength propagation from EEGModelConfig -> trunk + CFMHead + SummaryPredictor.
    cfg = EEGModelConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        patch_len=128,
        layer_types=("t", "s"),
        rope_min_wavelength=min_wl,
        rope_max_wavelength=max_wl,
        qk_norm=True,
    )
    trunk = EEGNeoBERT(cfg)
    obj = EEGPretrainObjective(
        trunk,
        hidden_size=32,
        depths=(1, 2),
        patch_len=128,
        predictor_size=16,
        use_cfm=True,
        cfm_weight=0.1,
        summary_weight=0.1,
        summary_heads=4,
        summary_depth=1,
    )

    expected_min_freq = 2.0 * math.pi / max_wl
    expected_max_freq = 2.0 * math.pi / min_wl
    assert float(obj.cfm.coord_features.freqs.min()) == pytest.approx(
        expected_min_freq, rel=1e-5
    )
    assert float(obj.cfm.coord_features.freqs.max()) == pytest.approx(
        expected_max_freq, rel=1e-5
    )
    assert float(obj.summary.blocks[0].attn.rope.omega.min()) == pytest.approx(
        expected_min_freq, rel=1e-5
    )
    assert float(obj.summary.blocks[0].attn.rope.omega.max()) == pytest.approx(
        expected_max_freq, rel=1e-5
    )

    # End-to-end 15 s x 0.5 s patch forward pass: T_w = 30, C = 4, P = 128.
    B, T, C, P = 1, 30, 4, 128
    patches = torch.randn(B, T, C, P)
    coords = torch.zeros(B, T, C, 4)
    coords[..., 3] = torch.linspace(-7.25, 7.25, T).view(1, T, 1)
    mask = torch.zeros(B, T, C, dtype=torch.bool)
    mask[:, 10:14, :] = True
    valid = torch.ones(B, T, C, dtype=torch.bool)

    out = obj(EEGBatch(patches=patches, coords=coords, mask=mask, valid=valid), step=0)
    assert torch.isfinite(out["loss"])
    assert float(out["summary_loss"]) > 0.0
    assert float(out["cfm_loss"]) > 0.0
