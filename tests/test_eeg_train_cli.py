"""Formal EEG training entry point: config validation and dry-run wiring."""

from __future__ import annotations

from pathlib import Path

import yaml

from neobert.eeg import train as eeg_train


ROOT = Path(__file__).resolve().parents[1]


def _tiny_config(tmp_path: Path) -> Path:
    cfg = {
        "model": {
            "model_type": "neobert",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_len": 16,
            "stem_type": "hybrid",
            "layer_types": ["t", "s"],
        },
        "objective": {
            "depths": [1, 2],
            "predictor_size": 16,
            "jepa_weight": 1.0,
            "sigreg_weight": 0.05,
            "sigreg_temporally_centered": True,
        },
        "masking": {
            "span_choices": [3, 4, 5],
            "span_prob": 1.0,
            "channel_prob": 0.0,
            "bilateral_prob": 0.0,
            "spatial_prob": 0.0,
            "channel_consistent": True,
        },
        "schedule": {"start_ratio": 0.5, "end_ratio": 0.5},
        "optimizer": {"lr": 3.0e-4},
        "scheduler": {"decay": "cosine", "warmup_steps": 1, "decay_steps": 10},
        "trainer": {"max_steps": 2, "mixed_precision": "no", "seed": 0},
        "data": {"corpus_dir": "unused"},
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_dry_run_builds_the_configured_recipe(tmp_path, capsys):
    config = _tiny_config(tmp_path)
    assert eeg_train.main(["--config", str(config), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "trunk_params=" in out
    assert "stem=hybrid" in out
    assert "p(span/channel/bilateral/spatial)=1.00/0.00/0.00/0.00" in out
    assert "sigreg=0.05" in out


def test_dry_run_applies_overrides(tmp_path, capsys):
    config = _tiny_config(tmp_path)
    code = eeg_train.main(
        [
            "--config", str(config),
            "--dry-run",
            "--set", "masking.span_choices=[3]",
            "--max-steps", "7",
        ]
    )
    assert code == 0
    assert "span=(3,)" in capsys.readouterr().out


def test_locked_config_parses_and_is_complete():
    cfg = yaml.safe_load((ROOT / "conf" / "eeg_pretraining.yaml").read_text())
    eeg_train._validate(cfg)
    assert cfg["model"]["stem_type"] == "hybrid"
    assert cfg["masking"]["span_prob"] == 1.0
    assert cfg["masking"]["channel_consistent"] is True
    assert cfg["objective"]["sigreg_weight"] == 0.05
