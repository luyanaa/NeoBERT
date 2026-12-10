"""Tests for the Layer-1 source adapters and corpus builder.

Optional third-party readers (MNE/Braindecode/TorchEEG installation) are not
required: the tests exercise the in-memory TorchEEG/Braindecode contracts and
the FieldTrip ``.mat`` path with scipy.  The MNE adapter is covered separately
when mne is installed in the environment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from neobert.eeg.ingest import build_corpus, ingest_records
from neobert.eeg.preprocess import PreprocessConfig
from neobert.eeg.shards import ShardWriter, ShardedEEGDataset, verify_shard_corpus
from neobert.eeg.sources import (
    SourceRecord,
    iter_braindecode_records,
    iter_fieldtrip_records,
    iter_torcheeg_records,
    unit_scale_from_name,
)


def _write_fieldtrip(path: Path, *, channels=("C3", "C4", "P3", "P4"), fs=64.0, seconds=2.0, trials=2):
    signal = np.random.default_rng(0).normal(size=(len(channels), int(fs * seconds)))
    cell = np.empty((1, trials), dtype=object)
    for index in range(trials):
        cell[0, index] = signal + index
    sio.savemat(
        path,
        {
            "data": {
                "trial": cell,
                "label": np.asarray(channels, dtype=object),
                "fsample": fs,
            }
        },
    )


def _preprocess() -> PreprocessConfig:
    return PreprocessConfig(
        target_sfreq=64.0,
        bandpass=(1.0, 20.0),
        window_seconds=2.0,
        min_valid_channels=1,
        max_abs_uv=1000.0,
    )


@pytest.mark.parametrize(
    ("name", "scale"),
    [("uV", 1.0), ("µV", 1.0), ("V", 1e6), ("mV", 1e3), (2.0, 2.0)],
)
def test_unit_scale_from_name(name, scale):
    assert unit_scale_from_name(name) == scale


def test_source_record_rejects_bad_shapes():
    with pytest.raises(ValueError, match="signal must be"):
        SourceRecord(np.zeros((1, 2, 3)), ("C3",), 256, "demo", "sub-1")
    with pytest.raises(ValueError, match="channels"):
        SourceRecord(np.zeros((2, 10)), ("C3",), 256, "demo", "sub-1")


def test_fieldtrip_concat_and_trial_boundaries(tmp_path):
    path = tmp_path / "sub-01.mat"
    _write_fieldtrip(path, trials=2)

    joined = list(
        iter_fieldtrip_records([path], dataset_id="ft", subject_id="sub-01", units="uV")
    )
    assert len(joined) == 1
    assert joined[0].signal.shape == (4, 2 * 2 * 64)
    assert joined[0].subject_id == "sub-01"

    separate = list(
        iter_fieldtrip_records(
            [path],
            dataset_id="ft",
            subject_id="sub-01",
            units="uV",
            concat_trials=False,
        )
    )
    assert len(separate) == 2
    assert separate[0].signal.shape == (4, 2 * 64)
    assert separate[0].session_id.endswith("trial0000")


def test_torcheeg_adapter_contract():
    class FakeTorchEEG:
        channels = ("C3", "C4", "P3", "P4")
        sampling_rate = 64

        def __len__(self):
            return 3

        def __getitem__(self, index):
            rng = np.random.default_rng(index)
            return rng.normal(size=(4, 128)), 0

    records = list(
        iter_torcheeg_records(
            FakeTorchEEG(),
            dataset_id="seeded",
            subject_id="sub-1",
            concat_trials=True,
        )
    )
    assert len(records) == 1
    assert records[0].signal.shape == (4, 3 * 128)
    assert records[0].sfreq == 64.0


def test_braindecode_window_fallback():
    class FakeBraindecode:
        datasets = []

        def __len__(self):
            return 2

        def __getitem__(self, index):
            return np.random.default_rng(index).normal(size=(4, 128)), 0, index

        def get_metadata(self):
            return {"subject": ["sub-1", "sub-1"]}

    records = list(
        iter_braindecode_records(
            FakeBraindecode(),
            dataset_id="bd",
            subject_id="sub-1",
            channel_names=("C3", "C4", "P3", "P4"),
            sfreq=64.0,
            use_raw=False,
            concat_windows=True,
        )
    )
    assert len(records) == 1
    assert records[0].signal.shape == (4, 2 * 128)


def test_mne_fif_adapter_when_installed(tmp_path):
    mne = pytest.importorskip("mne")
    import neobert.eeg.sources as sources

    raw = mne.io.RawArray(
        1e-6 * np.random.default_rng(0).normal(size=(4, int(256 * 6))),
        mne.create_info(["C3", "C4", "P3", "P4"], sfreq=256.0, ch_types="eeg"),
        verbose=False,
    )
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"), verbose=False)
    path = tmp_path / "sub-01_raw.fif"
    raw.save(path, overwrite=True, verbose=False)

    uV = next(
        sources.iter_mne_records(
            [path], dataset_id="mne-demo", units="uV", max_seconds=2.0
        )
    )
    V = next(
        sources.iter_mne_records(
            [path], dataset_id="mne-demo", units="V", max_seconds=2.0
        )
    )
    assert uV.signal.shape == (4, 513)
    assert uV.channel_names == ("C3", "C4", "P3", "P4")
    assert uV.coords is not None and uV.coords.shape == (4, 3)
    assert np.allclose(uV.signal, V.signal, atol=1e-5)

    chunks = list(
        sources.iter_mne_records(
            [path],
            dataset_id="mne-demo",
            units="uV",
            chunk_seconds=2.0,
            chunk_overlap_seconds=0.0,
        )
    )
    assert len(chunks) == 3
    assert chunks[0].session_id.endswith("chunk0000")
    assert chunks[0].signal.shape[0] == 4


def test_moabb_adapter_contract_when_mne_installed():
    mne = pytest.importorskip("mne")
    import neobert.eeg.sources as sources

    raw = mne.io.RawArray(
        1e-6 * np.random.default_rng(0).normal(size=(4, int(256 * 6))),
        mne.create_info(["C3", "C4", "P3", "P4"], sfreq=256.0, ch_types="eeg"),
        verbose=False,
    )

    class FakeMOABB:
        def get_data(self):
            return {"sub-1": {"ses-1": {"run-1": raw}}}

    record = next(
        sources.iter_moabb_records(
            FakeMOABB(), dataset_id="moabb-demo", units="uV", max_seconds=2.0
        )
    )
    assert record.subject_id == "sub-1"
    assert record.session_id == "ses-1"
    assert record.signal.shape == (4, 513)


def test_ingest_records_constraints_and_split(tmp_path):
    cfg = _preprocess()
    records = [
        SourceRecord(
            np.random.default_rng(1).normal(size=(4, 64 * 10)),
            ("C3", "C4", "P3", "P4"),
            64.0,
            "demo",
            "sub-01",
            reference_type="average",
        ),
        SourceRecord(
            np.random.default_rng(2).normal(size=(4, 64 * 1)),
            ("C3", "C4", "P3", "P4"),
            64.0,
            "demo",
            "sub-02",
            reference_type="average",
        ),
        SourceRecord(
            np.random.default_rng(3).normal(size=(4, 64 * 10)),
            ("C3", "C4", "P3", "P4"),
            64.0,
            "demo",
            "sub-02",
            reference_type="average",
        ),
    ]
    writer = ShardWriter(
        tmp_path / "corpus", config=cfg, manifest_format="jsonl", skip_heldout=True
    )
    report = {"sources": [], "errors": []}
    source = ingest_records(
        records,
        writer,
        source_name="demo",
        spec={"split": "by_subject", "val_subjects": ["sub-02"]},
        corpus={},
        constraints={"min_channels": 4, "min_sfreq": 10, "min_record_seconds": 2},
        report=report,
    )
    assert source["seen"] == 3
    assert source["written_records"] == 2
    assert source["skipped"] == {"record_too_short": 1}
    writer.finalize()
    splits = json.loads((tmp_path / "corpus" / "splits.json").read_text())
    assert "demo:sub-02" in splits["val_subjects"]
    assert "demo:sub-01" in splits["train_subjects"]


def test_build_corpus_respects_heldout_gate(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_fieldtrip(source_dir / "sub-01.mat")
    config = {
        "corpus": {
            "root_dir": str(tmp_path / "corpus"),
            "manifest_format": "jsonl",
            "skip_heldout": True,
            "heldout_datasets": ["ft"],
            "constraints": {"min_channels": 4, "min_sfreq": 10, "min_record_seconds": 2},
            "preprocess": {
                "target_sfreq": 64,
                "bandpass": [1, 20],
                "window_seconds": 2,
                "min_valid_channels": 1,
                "max_abs_uv": 1000,
            },
        },
        "sources": [
            {
                "name": "fieldtrip",
                "kind": "fieldtrip",
                "dataset_id": "ft",
                "paths": [str(source_dir)],
                "suffixes": [".mat"],
                "split": "train",
            }
        ],
    }
    report = build_corpus(config)
    assert report["counts"]["windows"] == 0
    assert report["sources"][0]["skipped"] == {"heldout": 1}


def test_build_corpus_fieldtrip_end_to_end(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_fieldtrip(source_dir / "sub-01.mat")
    _write_fieldtrip(source_dir / "sub-02.mat")

    config = {
        "corpus": {
            "root_dir": str(tmp_path / "corpus"),
            "manifest_format": "jsonl",
            "skip_heldout": True,
            "val_fraction": 0.0,
            "constraints": {
                "min_channels": 4,
                "min_sfreq": 10,
                "min_record_seconds": 2,
            },
            "preprocess": {
                "target_sfreq": 64,
                "bandpass": [1, 20],
                "window_seconds": 2,
                "min_valid_channels": 1,
                "max_abs_uv": 1000,
            },
        },
        "sources": [
            {
                "name": "fieldtrip",
                "kind": "fieldtrip",
                "dataset_id": "ft",
                "paths": [str(source_dir)],
                "suffixes": [".mat"],
                "split": "by_subject",
                "units": "uV",
            }
        ],
    }
    report = build_corpus(config)
    assert report["status"] == "ok"
    assert report["counts"]["windows"] > 0
    assert report["counts"]["by_split"]["train"] > 0
    assert report["verified"]["counts"] == report["counts"]
    assert (tmp_path / "corpus" / "ingest_report.json").is_file()

    dataset = ShardedEEGDataset(
        tmp_path / "corpus",
        split="train",
        patch_samples=16,
        patch_stride=16,
        verify=True,
    )
    sample = dataset[0]
    assert sample["patches"].ndim == 3
    assert sample["coords"].shape[-1] == 4
    assert sample["valid"].shape == sample["coords"].shape[:2]
    verify_shard_corpus(tmp_path / "corpus")
