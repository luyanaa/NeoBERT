"""Guards for the ablation harness: corpus identity and split disjointness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_ablation():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_eegmmidb_ablation.py"
    spec = importlib.util.spec_from_file_location("abl_guards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corpus_fingerprint_tracks_split_and_runs():
    abl = _load_ablation()
    base = dict(
        train_subjects=[1, 2, 3],
        val_subjects=[4],
        runs=[4, 8, 12],
        window_seconds=15.0,
        target_sfreq=256.0,
    )
    first = abl.corpus_fingerprint(**base)
    assert first == abl.corpus_fingerprint(**base)  # deterministic
    assert first != abl.corpus_fingerprint(**{**base, "train_subjects": [1, 2]})
    assert first != abl.corpus_fingerprint(**{**base, "val_subjects": [5]})
    assert first != abl.corpus_fingerprint(**{**base, "runs": [1, 2, 3]})
    assert first != abl.corpus_fingerprint(**{**base, "window_seconds": 10.0})
    # ordering of subject lists is not part of the identity
    assert first == abl.corpus_fingerprint(**{**base, "train_subjects": [3, 1, 2]})


def test_reusing_an_unfingerprinted_corpus_is_refused(tmp_path):
    abl = _load_ablation()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "build_meta.json").write_text(json.dumps({"counts": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="rebuild"):
        abl.build_eegmmidb_corpus(
            corpus_dir=corpus,
            raw_dir=tmp_path / "raw",
            train_subjects=[1, 2],
            val_subjects=[3],
            runs=[4],
        )


def test_reusing_a_corpus_from_another_split_is_refused(tmp_path):
    abl = _load_ablation()
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    fingerprint = abl.corpus_fingerprint(
        train_subjects=[9, 9], val_subjects=[3], runs=[4], window_seconds=15.0,
        target_sfreq=256.0,
    )
    (corpus / "build_meta.json").write_text(
        json.dumps({"counts": {}, "corpus_fingerprint": fingerprint}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        abl.build_eegmmidb_corpus(
            corpus_dir=corpus,
            raw_dir=tmp_path / "raw",
            train_subjects=[1, 2],
            val_subjects=[3],
            runs=[4],
        )
