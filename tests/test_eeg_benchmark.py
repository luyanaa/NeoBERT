"""Contract tests for the evaluation-side held-out registry and launcher."""

import pytest

from neobert.eeg.benchmark import (
    PROTOCOLS,
    expand_heldout,
    heldout_registry,
    missing_from,
    neuralbench_command,
)
from neobert.eeg.preprocess import DEFAULT_HELD_OUT_DATASETS


def test_registry_is_the_code_owned_list():
    assert heldout_registry() == set(DEFAULT_HELD_OUT_DATASETS)


def test_expand_heldout_never_narrows_the_registry():
    narrowed = ["tuab"]
    expanded = expand_heldout(narrowed)
    assert set(DEFAULT_HELD_OUT_DATASETS) <= expanded
    assert "tuab" in expanded


def test_expand_heldout_accepts_local_benchmarks_and_normalises():
    expanded = expand_heldout([" MyBench ", ""])
    assert "mybench" in expanded
    assert set(DEFAULT_HELD_OUT_DATASETS) <= expanded


def test_missing_from_reports_forgotten_benchmarks():
    forgotten = missing_from(["tuab", "tuev"])
    assert "faced" in forgotten
    assert "tuab" not in forgotten


def test_neuralbench_command_matches_documented_cli():
    argv = neuralbench_command(
        model="universal_brain_eeg",
        protocols=("frozen_no-agg_attentive", "lpft_no-agg_attentive"),
    )
    assert argv == [
        "neuralbench",
        "eeg",
        "lite",
        "-m",
        "universal_brain_eeg",
        "-w",
        "frozen_no-agg_attentive",
        "lpft_no-agg_attentive",
    ]


def test_neuralbench_command_appends_checkpoint():
    argv = neuralbench_command(
        model="neobert_eeg", checkpoint="hf://facebook/universal-brain-small"
    )
    assert argv[-2:] == ["--checkpoint", "hf://facebook/universal-brain-small"]


def test_neuralbench_command_rejects_unknown_protocol():
    with pytest.raises(ValueError, match="unknown protocol"):
        neuralbench_command(model="m", protocols=("not_a_protocol",))


def test_neuralbench_command_rejects_unknown_device():
    with pytest.raises(ValueError, match="device must be one of"):
        neuralbench_command(model="m", device="eeglab")


def test_protocols_are_named_like_neuralbench():
    # Two names must match NeuralBench's published protocol ids verbatim,
    # otherwise results are not comparable.
    assert "frozen_no-agg_attentive" in PROTOCOLS
    assert "lpft_no-agg_attentive" in PROTOCOLS
