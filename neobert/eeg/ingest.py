"""Layer-1 corpus builder: source discovery -> Layer-2 QC -> int16 shards.

This is intentionally an orchestration layer, not another preprocessing
implementation:

1. resolve one source spec (MNE file glob, FieldTrip struct, TorchEEG object,
   Braindecode/MOABB dataset);
2. enforce the corpus constraints from ``EEG-Datasets.md`` (native channel and
   sampling-rate gates, no interpolation);
3. assign subject-level train/val split before any window is written;
4. hand each continuous record to :class:`neobert.eeg.shards.ShardWriter`.

The output is exactly the corpus consumed by
:class:`neobert.eeg.shards.ShardedEEGDataset` and
:func:`neobert.eeg.shards.build_sharded_dataloader`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .benchmark import expand_heldout
from .preprocess import PreprocessConfig, preprocess_and_qc
from .shards import ShardWriter, verify_shard_corpus
from .sources import (
    MNE_SUFFIXES,
    SourceRecord,
    iter_braindecode_records,
    iter_fieldtrip_records,
    iter_mne_records,
    iter_moabb_records,
    iter_torcheeg_records,
    load_factory,
)

__all__ = ["build_corpus", "ingest_records"]


def _get(mapping: Any, key: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if hasattr(mapping, "get"):
        return mapping.get(key, default)
    return default


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Path)):
        return [value]
    if isinstance(value, Mapping):
        return [value]
    return list(value)


def _plain(value: Any) -> Any:
    """Convert OmegaConf containers to plain Python for library factories."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(value, (DictConfig, ListConfig)):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:
        pass
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _preprocess_config(raw: Any) -> PreprocessConfig:
    values = _plain(raw) if raw is not None else {}
    if not isinstance(values, Mapping):
        raise TypeError("corpus.preprocess must be a mapping")
    allowed = {field.name for field in fields(PreprocessConfig)}
    kwargs = {key: value for key, value in values.items() if key in allowed}
    for key in ("bandpass", "notch_freqs"):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = tuple(kwargs[key])
    # Source adapters always hand Layer 2 microvolts.  Do not let a stale
    # global unit_scale multiply them a second time.
    kwargs["unit_scale"] = 1.0
    return PreprocessConfig(**kwargs)


# Shard-geometry fields.  These define the on-disk format (window length,
# sample count) and the int16 microvolt scale, so every recording in one corpus
# root must agree on them.  A source that needs different values needs its own
# corpus root, not an override.
SHARED_GEOMETRY_FIELDS = (
    "target_sfreq",
    "window_seconds",
    "window_stride_seconds",
    "max_abs_uv",
)


def _assert_shared_geometry(
    base: PreprocessConfig, override: PreprocessConfig, source_name: str
) -> None:
    """Refuse a per-source override that would corrupt the shard format."""
    conflicts = [
        f"{field}={getattr(override, field)!r} (corpus {getattr(base, field)!r})"
        for field in SHARED_GEOMETRY_FIELDS
        if getattr(override, field) != getattr(base, field)
    ]
    if conflicts:
        raise ValueError(
            f"source {source_name!r} overrides shard geometry ("
            + ", ".join(conflicts)
            + "). Every recording in one corpus root must share it; build a "
            "separate corpus root per device/sampling geometry instead."
        )


def _resolve_source_preprocess(
    corpus_raw: Any, spec: Any, source_name: str
) -> PreprocessConfig | None:
    """Merge a source-level ``preprocess`` block over the corpus-level one.

    Returns ``None`` when the source declares no override, so the writer's config
    is used verbatim.  Raises if the override touches shard geometry.
    """
    override_raw = _get(spec, "preprocess", None)
    if not override_raw:
        return None
    merged = dict(_plain(corpus_raw) or {})
    merged.update(_plain(override_raw) or {})
    resolved = _preprocess_config(merged)
    _assert_shared_geometry(_preprocess_config(corpus_raw), resolved, source_name)
    return resolved


def _matches_suffix(path: Path, suffixes: Sequence[str]) -> bool:
    if not suffixes:
        return True
    name = path.name.lower()
    return any(name.endswith(str(suffix).lower()) for suffix in suffixes)


def _expand_paths(
    raw_paths: Any,
    *,
    suffixes: Sequence[str] | None = None,
    pattern: str | None = None,
    recursive: bool = True,
    max_files: int | None = None,
) -> list[Path]:
    """Expand files, directories, and glob patterns deterministically."""
    paths: list[Path] = []
    suffixes = None if suffixes is None else [str(s) for s in _as_list(suffixes)]
    for raw in _as_list(raw_paths):
        text = os.path.expandvars(str(raw))
        if any(char in text for char in "*?["):
            paths.extend(
                Path(p).expanduser()
                for p in sorted(glob.glob(os.path.expanduser(text), recursive=recursive))
            )
            continue
        path = Path(text).expanduser()
        if path.is_dir():
            iterator = path.rglob(pattern or "*") if recursive else path.glob(pattern or "*")
            paths.extend(sorted(p for p in iterator if p.is_file()))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"source path does not exist: {path}")
    seen: set[str] = set()
    deduped: list[Path] = []
    for path in paths:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    if suffixes:
        deduped = [path for path in deduped if _matches_suffix(path, suffixes)]
    if max_files is not None:
        deduped = deduped[: int(max_files)]
    return deduped


def _coords_spec(value: Any) -> bool | np.ndarray | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float32)
    text = str(value).strip().lower()
    if text in ("montage", "auto", "true"):
        return True
    if text in ("none", "false", "off"):
        return False
    raise ValueError(f"unsupported coords setting {value!r}")


def _common_source_args(spec: Any) -> dict[str, Any]:
    return {
        "dataset_id": str(_get(spec, "dataset_id", _get(spec, "name", "unknown"))),
        "subject_id": _get(spec, "subject_id"),
        "session_id": _get(spec, "session_id"),
        "subject_regex": _get(spec, "subject_regex"),
        "reference_type": str(_get(spec, "reference_type", "unknown")),
        "units": _get(spec, "units", "uV"),
        "include_channels": _get(spec, "include_channels"),
        "exclude_channels": _get(spec, "exclude_channels"),
        "coords": _coords_spec(_get(spec, "coords")),
    }


def _factory_source(spec: Any) -> Any:
    factory = _get(spec, "factory")
    if factory is None:
        raise ValueError(
            f"source {_get(spec, 'name', '?')!r} needs factory='module:function'"
        )
    return load_factory(factory, _plain(_get(spec, "factory_kwargs", {})))


def _iter_source(spec: Any) -> Iterator[SourceRecord]:
    kind = str(_get(spec, "kind", "mne")).strip().lower()
    common = _common_source_args(spec)

    if kind == "mne":
        files = _expand_paths(
            _get(spec, "paths"),
            suffixes=_get(spec, "suffixes", tuple(MNE_SUFFIXES)),
            pattern=_get(spec, "pattern"),
            recursive=bool(_get(spec, "recursive", True)),
            max_files=_get(spec, "max_files"),
        )
        if not files:
            raise FileNotFoundError(
                f"no MNE files matched source {_get(spec, 'name', '?')!r}"
            )
        yield from iter_mne_records(
            files,
            dataset_id=common["dataset_id"],
            subject_id=common["subject_id"],
            session_id=common["session_id"],
            subject_regex=common["subject_regex"],
            reference_type=common["reference_type"],
            units=common["units"],
            include_channels=common["include_channels"],
            exclude_channels=common["exclude_channels"],
            start_seconds=_get(spec, "start_seconds"),
            max_seconds=_get(spec, "max_seconds"),
            chunk_seconds=_get(spec, "chunk_seconds"),
            chunk_overlap_seconds=float(_get(spec, "chunk_overlap_seconds", 0.0)),
            coords=common["coords"],
            allow_non_eeg=bool(_get(spec, "allow_non_eeg", False)),
        )
        return

    if kind == "fieldtrip":
        files = _expand_paths(
            _get(spec, "paths"),
            suffixes=_get(spec, "suffixes", (".mat",)),
            pattern=_get(spec, "pattern"),
            recursive=bool(_get(spec, "recursive", True)),
            max_files=_get(spec, "max_files"),
        )
        if not files:
            raise FileNotFoundError(
                f"no FieldTrip files matched source {_get(spec, 'name', '?')!r}"
            )
        yield from iter_fieldtrip_records(
            files,
            dataset_id=common["dataset_id"],
            subject_id=common["subject_id"],
            session_id=common["session_id"] or "ses-01",
            subject_regex=common["subject_regex"],
            reference_type=common["reference_type"],
            units=common["units"],
            channel_names=_get(spec, "channel_names"),
            concat_trials=bool(_get(spec, "concat_trials", True)),
            coords=common["coords"],
            max_trials=_get(spec, "max_trials"),
        )
        return

    if kind == "torcheeg":
        dataset = _factory_source(spec)
        subject_id = common["subject_id"] or _get(spec, "subject_id")
        if subject_id is None:
            raise ValueError("TorchEEG source requires subject_id")
        yield from iter_torcheeg_records(
            dataset,
            dataset_id=common["dataset_id"],
            subject_id=str(subject_id),
            session_id=common["session_id"] or "ses-01",
            channel_names=_get(spec, "channel_names"),
            sfreq=_get(spec, "sfreq"),
            reference_type=common["reference_type"],
            units=common["units"],
            concat_trials=bool(_get(spec, "concat_trials", True)),
            max_samples=_get(spec, "max_samples"),
            coords=common["coords"],
        )
        return

    if kind == "braindecode":
        dataset = _factory_source(spec)
        yield from iter_braindecode_records(
            dataset,
            dataset_id=common["dataset_id"],
            subject_id=common["subject_id"],
            session_id=common["session_id"],
            channel_names=_get(spec, "channel_names"),
            sfreq=_get(spec, "sfreq"),
            reference_type=common["reference_type"],
            units=common["units"],
            use_raw=bool(_get(spec, "use_raw", True)),
            concat_windows=bool(_get(spec, "concat_windows", True)),
            max_windows=_get(spec, "max_windows"),
            include_channels=common["include_channels"],
            exclude_channels=common["exclude_channels"],
            coords=common["coords"],
        )
        return

    if kind == "moabb":
        dataset = _factory_source(spec)
        yield from iter_moabb_records(
            dataset,
            dataset_id=common["dataset_id"],
            subjects=_get(spec, "subjects"),
            reference_type=common["reference_type"],
            units=common["units"],
            include_channels=common["include_channels"],
            exclude_channels=common["exclude_channels"],
            max_seconds=_get(spec, "max_seconds"),
            coords=common["coords"],
        )
        return

    raise ValueError(f"unsupported source kind {kind!r}")


def _canonical_subject(record: SourceRecord) -> str:
    if record.canonical_subject_id:
        return str(record.canonical_subject_id)
    return f"{record.dataset_id.lower()}:{record.subject_id}"


def _resolve_split(
    record: SourceRecord,
    spec: Any,
    corpus: Any,
) -> str:
    split = str(_get(spec, "split", "train")).strip().lower()
    val_subjects = {
        str(value)
        for value in (
            _as_list(_get(spec, "val_subjects"))
            + _as_list(_get(corpus, "val_subjects"))
        )
    }
    canonical = _canonical_subject(record)
    by_subject = bool(_get(spec, "split_by_subject", False)) or split in {
        "auto",
        "subject",
        "by_subject",
    }
    if by_subject:
        if canonical in val_subjects or record.subject_id in val_subjects:
            return "val"
        fraction = float(
            _get(spec, "val_fraction", _get(corpus, "val_fraction", 0.0)) or 0.0
        )
        if fraction > 0.0:
            if not 0.0 < fraction < 1.0:
                raise ValueError("val_fraction must be in (0, 1)")
            # Stable subject-level split: no run-to-run randomness and no
            # dependence on source iteration order.
            digest = hashlib.sha256(canonical.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big") / 2**64
            if bucket < fraction:
                return "val"
        return "train"
    if split not in ("train", "val", "heldout_excluded"):
        raise ValueError(f"invalid split {split!r}")
    return split


def _constraint_skip(
    record: SourceRecord,
    constraints: Mapping[str, Any],
    preprocess: PreprocessConfig,
) -> str | None:
    n_channels = len(record.channel_names)
    min_channels = int(constraints.get("min_channels", 19))
    max_channels = int(constraints.get("max_channels", 256))
    min_sfreq = float(constraints.get("min_sfreq", 200.0))
    min_seconds = float(constraints.get("min_record_seconds", preprocess.window_seconds))
    if n_channels < min_channels:
        return "too_few_channels"
    if n_channels > max_channels:
        return "too_many_channels"
    if record.sfreq < min_sfreq:
        return "low_sfreq"
    if record.signal.shape[1] / record.sfreq + 1e-9 < min_seconds:
        return "record_too_short"
    return None


def ingest_records(
    records: Iterable[SourceRecord],
    writer: ShardWriter,
    *,
    source_name: str,
    spec: Any,
    corpus: Any,
    constraints: Mapping[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    max_records: int | None = None,
    preprocess: PreprocessConfig | None = None,
    device: str = "eeg",
) -> dict[str, Any]:
    """Write records into ``writer`` with constraint gates and split assignment.

    This function is public so alternate source iterators (e.g. an in-house
    DICOM/EGI reader) can reuse the exact same validation, split, and shard
    path without going through a YAML source spec.

    ``preprocess`` overrides the writer's config for QC/filtering only; the
    shard geometry (window length, sampling rate, int16 scale) always comes from
    the writer.  ``device`` is stored per recording so a later per-device input
    adapter can condition on it without re-ingesting.
    """
    constraints = constraints or {}
    effective = writer.config if preprocess is None else preprocess
    use_override = preprocess is not None
    source_report: dict[str, Any] = {
        "source": source_name,
        "device": str(device),
        "seen": 0,
        "written_records": 0,
        "written_windows": 0,
        "skipped": {},
        "errors": 0,
    }
    if use_override:
        source_report["preprocess_override"] = sorted(
            key
            for key in fields(PreprocessConfig)
            if getattr(effective, key.name) != getattr(writer.config, key.name)
        )
    if report is not None:
        report.setdefault("sources", []).append(source_report)

    for index, record in enumerate(records):
        if max_records is not None and index >= int(max_records):
            break
        source_report["seen"] += 1
        skip = _constraint_skip(record, constraints, effective)
        if skip is not None:
            skipped = source_report["skipped"]
            skipped[skip] = skipped.get(skip, 0) + 1
            continue
        split = _resolve_split(record, spec, corpus)
        heldout = (
            record.dataset_id.lower() in writer.heldout_datasets
            or _canonical_subject(record) in writer.heldout_subject_ids
            or record.subject_id in writer.heldout_subject_ids
        )
        if heldout and split != "heldout_excluded":
            if writer.skip_heldout:
                skipped = source_report["skipped"]
                skipped["heldout"] = skipped.get("heldout", 0) + 1
                continue
            raise ValueError(
                "held-out dataset/subject cannot enter train or val: "
                f"{record.dataset_id!r}/{record.subject_id!r}"
            )
        try:
            written = writer.add_record(
                signal=None if use_override else record.signal,
                qc_result=(
                    preprocess_and_qc(
                        signal=record.signal,
                        sfreq=record.sfreq,
                        reference_type=record.reference_type,
                        config=effective,
                    )
                    if use_override
                    else None
                ),
                device=device,
                channel_names=record.channel_names,
                sfreq=record.sfreq,
                dataset_id=record.dataset_id,
                subject_id=record.subject_id,
                session_id=record.session_id,
                split=split,
                reference_type=record.reference_type,
                coords=record.coords,
                canonical_subject_id=record.canonical_subject_id,
            )
        except Exception as error:
            source_report["errors"] += 1
            if report is not None:
                report.setdefault("errors", []).append(
                    {
                        "source": source_name,
                        "dataset_id": record.dataset_id,
                        "subject_id": record.subject_id,
                        "session_id": record.session_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            if not bool(_get(corpus, "continue_on_error", False)):
                raise
            continue
        source_report["written_windows"] += written
        if written:
            source_report["written_records"] += 1
        else:
            skipped = source_report["skipped"]
            skipped["no_qc_windows"] = skipped.get("no_qc_windows", 0) + 1
    return source_report


def build_corpus(
    config: Any,
    *,
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a sharded EEG corpus from a source YAML/OmegaConf mapping.

    The top-level schema is::

        corpus:
          root_dir: data/eeg_corpus_v1
          heldout_datasets: [...]
          continue_on_error: true
          constraints: {min_channels: 19, min_sfreq: 200}
          preprocess: {target_sfreq: 256, window_seconds: 5}
        sources:
          - {name: icare, kind: mne, paths: [...], split: train}
    """
    corpus = _get(config, "corpus", config)
    sources = _as_list(_get(config, "sources", _get(corpus, "sources", [])))
    if not sources:
        raise ValueError("config must contain a non-empty 'sources' list")

    corpus_preprocess_raw = _get(corpus, "preprocess", {})
    preprocess = _preprocess_config(corpus_preprocess_raw)
    constraints = _plain(_get(corpus, "constraints", {})) or {}
    root = Path(root_dir or _get(corpus, "root_dir", "data/eeg_corpus_v1"))
    heldout = _get(corpus, "heldout_datasets")
    configured_heldout = None if heldout is None else [str(v) for v in _as_list(heldout)]
    # A corpus YAML may add held-out corpora but never remove one from the
    # code-owned registry, otherwise a forgotten benchmark leaks silently.
    heldout_set = expand_heldout(configured_heldout)
    heldout_subject_ids = set(str(v) for v in _as_list(_get(corpus, "heldout_subject_ids")))
    subject_file = _get(corpus, "heldout_subject_ids_file")
    if subject_file:
        subject_path = Path(os.path.expandvars(str(subject_file))).expanduser()
        if not subject_path.is_file():
            raise FileNotFoundError(f"heldout_subject_ids_file not found: {subject_path}")
        for line in subject_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                heldout_subject_ids.add(line)
    heldout_subjects = frozenset(heldout_subject_ids)
    # TUH/TUEV are patient-level corpora: ingesting them for pretraining without
    # an explicit held-out patient list leaks evaluation patients into training.
    tuh_sources = [
        str(_get(spec, "dataset_id", _get(spec, "name", ""))).lower()
        for spec in sources
        if bool(_get(spec, "enabled", True))
    ]
    tuh_sources = [
        name for name in tuh_sources if name.startswith(("tuab", "tuev"))
    ]
    skip_heldout = bool(_get(corpus, "skip_heldout", True))
    if tuh_sources and not skip_heldout and not heldout_subjects:
        raise ValueError(
            "TUH sources "
            f"{sorted(set(tuh_sources))} are enabled while skip_heldout is false, "
            "but no heldout_subject_ids/heldout_subject_ids_file is configured: "
            "patient-level leakage is guaranteed. Configure the held-out patient "
            "list or keep skip_heldout: true."
        )
    writer = ShardWriter(
        root_dir=root,
        config=preprocess,
        max_shard_bytes=int(_get(corpus, "max_shard_bytes", 2 * 1024**3)),
        manifest_format=_get(corpus, "manifest_format"),
        heldout_datasets=heldout_set,
        heldout_subject_ids=heldout_subjects,
        skip_heldout=skip_heldout,
    )

    report: dict[str, Any] = {
        "root_dir": str(root),
        "status": "ok",
        "sources": [],
        "errors": [],
        "counts": {},
        "heldout_datasets": sorted(heldout_set),
        "heldout_added": sorted(
            heldout_set - ({str(v) for v in configured_heldout} if configured_heldout else set())
        ),
    }
    try:
        for spec in sources:
            if not bool(_get(spec, "enabled", True)):
                continue
            name = str(_get(spec, "name", _get(spec, "dataset_id", "source")))
            max_records = _get(spec, "max_records")
            device = str(_get(spec, "device", "eeg"))
            # Config errors must abort, not be swallowed by continue_on_error.
            source_preprocess = _resolve_source_preprocess(
                corpus_preprocess_raw, spec, name
            )
            try:
                records = _iter_source(spec)
                ingest_records(
                    records,
                    writer,
                    source_name=name,
                    spec=spec,
                    corpus=corpus,
                    constraints=constraints,
                    report=report,
                    max_records=max_records,
                    preprocess=source_preprocess,
                    device=device,
                )
            except Exception as error:
                report["status"] = "partial"
                report["errors"].append(
                    {"source": name, "error": f"{type(error).__name__}: {error}"}
                )
                if not bool(_get(corpus, "continue_on_error", False)):
                    raise
        meta = writer.finalize()
        report["meta"] = meta
        report["counts"] = meta.get("counts", {})
        if bool(_get(corpus, "verify", True)):
            report["verified"] = verify_shard_corpus(root)
    except Exception:
        # A context-managed writer would close open files, but this explicit
        # path avoids finalizing a half-written corpus with misleading hashes.
        try:
            writer._close_handles()  # type: ignore[attr-defined]
        except Exception:
            pass
        raise

    report_path = root / "ingest_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Layer-1 source YAML")
    parser.add_argument("--root", default=None, help="override corpus output directory")
    args = parser.parse_args(argv)

    try:
        import yaml
    except ImportError as error:  # pragma: no cover
        raise ImportError("reading source YAML requires PyYAML") from error
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = build_corpus(config, root_dir=args.root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("status") == "ok" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
