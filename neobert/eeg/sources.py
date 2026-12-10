"""Source adapters for the Layer-1 EEG corpus builder.

The Layer-2/3 pipeline (:mod:`neobert.eeg.preprocess` and
:mod:`neobert.eeg.shards`) deliberately knows nothing about file formats.  This
module is the thin, replaceable boundary between those files and the rest of
the ecosystem:

* MNE-Python ``Raw`` objects / EDF-BDF-BrainVision-EEGLAB-FIF files
* FieldTrip ``.mat`` structs
* TorchEEG dataset objects (already constructed by the caller)
* Braindecode ``BaseConcatDataset`` objects, including their raw MNE runs
* MOABB dataset objects (via their MNE ``Raw`` output)

Every adapter emits :class:`SourceRecord` with the same conventions:

* ``signal`` is ``(channels, time)`` in **microvolts**;
* channel order is preserved and no spatial interpolation is performed;
* ``sfreq`` is the native sampling rate (the Layer-2 filter/resampler owns the
  conversion to 256 Hz);
* ``reference_type`` is metadata only; CAR is applied later and only when the
  source explicitly declares ``"average"``.

Optional libraries are imported lazily so importing the NeoBERT package does
not require MNE, TorchEEG, Braindecode, or MOABB.
"""
from __future__ import annotations

import importlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

__all__ = [
    "SourceRecord",
    "iter_mne_records",
    "iter_fieldtrip_records",
    "iter_torcheeg_records",
    "iter_braindecode_records",
    "iter_moabb_records",
    "load_factory",
    "unit_scale_from_name",
]

# File suffixes accepted by the generic MNE dispatcher.  Keep ``.mat`` out:
# FieldTrip structs need the FieldTrip adapter, not ``mne.io.read_raw``.
MNE_SUFFIXES = frozenset(
    {".edf", ".bdf", ".vhdr", ".set", ".cnt", ".gdf", ".fif", ".fif.gz"}
)


@dataclass
class SourceRecord:
    """One continuous recording, already normalized to microvolts.

    ``signal`` is intentionally not copied when it is already a contiguous
    ``float32`` array.  The Layer-2 writer consumes it synchronously and then
    releases it.
    """

    signal: np.ndarray
    channel_names: tuple[str, ...]
    sfreq: float
    dataset_id: str
    subject_id: str
    session_id: str = "ses-01"
    reference_type: str = "unknown"
    coords: np.ndarray | None = None
    canonical_subject_id: str | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.signal)
        if arr.ndim != 2:
            raise ValueError(f"signal must be (channels, time), got {arr.shape}")
        if arr.shape[0] != len(self.channel_names):
            raise ValueError(
                "signal channels must match channel_names: "
                f"{arr.shape[0]} != {len(self.channel_names)}"
            )
        if not self.channel_names:
            raise ValueError("channel_names must be non-empty")
        if not math.isfinite(float(self.sfreq)) or float(self.sfreq) <= 0:
            raise ValueError("sfreq must be positive and finite")
        if not str(self.dataset_id).strip():
            raise ValueError("dataset_id must be non-empty")
        if not str(self.subject_id).strip():
            raise ValueError("subject_id must be non-empty")

        # ``np.ascontiguousarray`` is a no-op for the common float32 path.
        self.signal = np.ascontiguousarray(arr, dtype=np.float32)
        self.channel_names = tuple(str(name) for name in self.channel_names)
        self.sfreq = float(self.sfreq)
        if self.coords is not None:
            coords = np.asarray(self.coords, dtype=np.float32)
            if coords.ndim != 2 or coords.shape[0] != len(self.channel_names):
                raise ValueError("coords must be (channels, 3) or (channels, 4)")
            if coords.shape[1] not in (3, 4):
                raise ValueError("coords must be (channels, 3) or (channels, 4)")
            self.coords = coords


def unit_scale_from_name(units: str | float | int | None) -> float:
    """Return a multiplier that converts ``units`` to microvolts.

    Numeric values are passed through.  The accepted names cover the units
    reported by MNE, FieldTrip, Braindecode, and TorchEEG.
    """
    if units is None:
        return 1.0
    if isinstance(units, (int, float)):
        scale = float(units)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("unit scale must be positive and finite")
        return scale
    key = str(units).strip().lower().replace("μ", "u").replace("µ", "u")
    mapping = {
        "uv": 1.0,
        "microvolt": 1.0,
        "microvolts": 1.0,
        "v": 1e6,
        "volt": 1e6,
        "volts": 1e6,
        "mv": 1e3,
        "millivolt": 1e3,
        "millivolts": 1e3,
        "1": 1.0,
    }
    if key not in mapping:
        raise ValueError(f"unsupported EEG unit {units!r}")
    return mapping[key]


def load_factory(spec: str | Callable[..., Any], kwargs: Mapping[str, Any] | None = None) -> Any:
    """Resolve ``"module:function"`` and call it with ``kwargs``.

    Factory-based adapters (TorchEEG/Braindecode/MOABB) need the caller's
    dataset construction arguments (paths, preprocessing choices, labels) and
    therefore accept a Python factory rather than trying to encode all library
    constructors in YAML.
    """
    if callable(spec):
        fn: Callable[..., Any] = spec
    else:
        text = str(spec)
        if ":" not in text:
            raise ValueError(
                f"factory must look like 'module:function', got {text!r}"
            )
        module_name, attr = text.split(":", 1)
        module = importlib.import_module(module_name)
        try:
            fn = getattr(module, attr)
        except AttributeError as error:
            raise ImportError(f"factory {text!r} not found") from error
        if not callable(fn):
            raise TypeError(f"factory {text!r} is not callable")
    return fn(**dict(kwargs or {}))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _coerce_signal(signal: Any, unit_scale: float) -> np.ndarray:
    if hasattr(signal, "detach"):
        signal = signal.detach().cpu().numpy()
    arr = np.asarray(signal)
    if arr.ndim == 3:
        # Common trial/window shapes: (1, C, T) or (C, T, 1).
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D (channels, time) array, got {arr.shape}")
    if unit_scale != 1.0:
        arr = arr.astype(np.float32, copy=False) * float(unit_scale)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _string_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, np.str_)):
        return (str(value),)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        # MATLAB/FieldTrip labels occasionally arrive as a nested cell array.
        if len(value) == 1 and isinstance(value[0], (list, tuple, np.ndarray)):
            return _string_list(value[0])
    return tuple(str(v) for v in value)


def _pick_channel_names(
    channel_names: Sequence[str],
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> list[str]:
    names = [str(name) for name in channel_names]
    if isinstance(include, str):
        include = (include,)
    if isinstance(exclude, str):
        exclude = (exclude,)
    if include:
        wanted = {str(name).lower() for name in include}
        missing = wanted - {name.lower() for name in names}
        if missing:
            raise ValueError(f"requested channels not present: {sorted(missing)}")
        names = [name for name in names if name.lower() in wanted]
    if exclude:
        blocked = {str(name).lower() for name in exclude}
        names = [name for name in names if name.lower() not in blocked]
    return names


def _subject_from_path(
    path: Path,
    regex: str | None = None,
    default: str | None = None,
) -> str:
    if default:
        return str(default)
    stem = path.stem
    if not regex:
        return stem
    match = None
    for candidate in (stem, str(path)):
        match = re.search(regex, candidate)
        if match:
            break
    if not match:
        raise ValueError(f"subject_regex {regex!r} did not match {path.name!r}")
    if match.groupdict().get("subject"):
        return str(match.group("subject"))
    if match.groups():
        return str(match.group(1))
    return str(match.group(0))


def _mne_subject_session(raw: Any, path: Path) -> tuple[str, str]:
    info = getattr(raw, "info", {})
    subject_info = info.get("subject_info") if hasattr(info, "get") else None
    subject = None
    if isinstance(subject_info, Mapping):
        subject = subject_info.get("his_id") or subject_info.get("id")
    subject = str(subject) if subject not in (None, "") else path.stem
    session = info.get("session_id") if hasattr(info, "get") else None
    session = str(session) if session not in (None, "") else "ses-01"
    return subject, session


def _mne_montage_coords(raw: Any, channel_names: Sequence[str]) -> np.ndarray | None:
    try:
        montage = raw.get_montage()
        if montage is None:
            return None
        positions = montage.get_positions().get("ch_pos", {})
        picked = [positions[name] for name in channel_names]
    except Exception:
        return None
    if len(picked) != len(channel_names):
        return None
    coords = np.asarray(picked, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        return None
    return coords


def _read_mne_raw(path: Path, verbose: str = "ERROR") -> Any:
    try:
        import mne
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError(
            "the MNE source adapter requires mne; install the eeg extra"
        ) from error

    suffix = path.suffix.lower()
    kwargs = dict(preload=False, verbose=verbose)
    if suffix == ".edf":
        return mne.io.read_raw_edf(path, **kwargs)
    if suffix == ".bdf":
        return mne.io.read_raw_bdf(path, **kwargs)
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(path, **kwargs)
    if suffix in {".set", ".fdt"}:
        return mne.io.read_raw_eeglab(path, **kwargs)
    if suffix == ".cnt":
        return mne.io.read_raw_cnt(path, **kwargs)
    if suffix == ".gdf":
        return mne.io.read_raw_gdf(path, **kwargs)
    if suffix == ".fif" or suffix == ".gz":
        return mne.io.read_raw_fif(path, **kwargs)
    return mne.io.read_raw(path, **kwargs)


def _record_from_mne_raw(
    raw: Any,
    path: Path,
    *,
    dataset_id: str,
    subject_id: str | None = None,
    session_id: str | None = None,
    reference_type: str = "unknown",
    unit_scale: float = 1.0,
    mne_units: str = "uV",
    include_channels: Sequence[str] | None = None,
    exclude_channels: Sequence[str] | None = None,
    start_seconds: float | None = None,
    max_seconds: float | None = None,
    coords: bool | np.ndarray | None = None,
    allow_non_eeg: bool = False,
) -> SourceRecord:
    import mne

    if include_channels or exclude_channels:
        names = _pick_channel_names(raw.ch_names, include_channels, exclude_channels)
        missing = set(names) - set(raw.ch_names)
        if missing:
            raise ValueError(f"channels not found in recording: {sorted(missing)}")
        raw.pick(names, verbose="ERROR")
    else:
        picks = mne.pick_types(
            raw.info,
            meg=False,
            eeg=True,
            eog=False,
            ecg=False,
            emg=False,
            stim=False,
            resp=False,
            misc=bool(allow_non_eeg),
        )
        if len(picks) == 0:
            raise ValueError(f"no EEG channels found in {path}")
        raw.pick(picks, verbose="ERROR")

    sfreq = float(raw.info["sfreq"])
    # MNE crop's tmax is the last sample time, not the nominal duration.
    duration = max(0.0, (raw.n_times - 1) / sfreq)
    tmin = max(0.0, float(start_seconds or 0.0))
    if tmin >= duration:
        raise ValueError(f"start_seconds {tmin} is beyond recording duration {duration}")
    tmax = duration if max_seconds is None else min(duration, tmin + float(max_seconds))
    if tmax <= tmin:
        raise ValueError("recording crop is empty")
    if tmin > 0 or tmax < duration:
        raw.crop(tmin=tmin, tmax=tmax, verbose="ERROR")

    names = tuple(str(name) for name in raw.ch_names)
    # ``mne_units`` selects the raw unit; ``unit_scale`` then converts that
    # unit to microvolts.  With the default uV both factors are 1.
    try:
        signal = raw.get_data(units=mne_units)
    except TypeError:  # pragma: no cover - old MNE fallback
        signal = raw.get_data()
        if mne_units.lower() in ("uv", "µv", "μv"):
            signal = signal * 1e6
    signal = _coerce_signal(signal, unit_scale)

    fallback_subject, fallback_session = _mne_subject_session(raw, path)
    chosen_subject = str(subject_id) if subject_id else fallback_subject
    chosen_session = str(session_id) if session_id else fallback_session

    chosen_coords: np.ndarray | None = None
    if isinstance(coords, np.ndarray):
        chosen_coords = coords
    elif coords is not False:
        chosen_coords = _mne_montage_coords(raw, names)
    return SourceRecord(
        signal=signal,
        channel_names=names,
        sfreq=sfreq,
        dataset_id=dataset_id,
        subject_id=chosen_subject,
        session_id=chosen_session,
        reference_type=reference_type,
        coords=chosen_coords,
    )


# ---------------------------------------------------------------------------
# MNE / EDF / BIDS / MOABB
# ---------------------------------------------------------------------------


def iter_mne_records(
    paths: Iterable[str | Path],
    *,
    dataset_id: str,
    subject_id: str | None = None,
    session_id: str | None = None,
    subject_regex: str | None = None,
    reference_type: str = "unknown",
    units: str | float | None = "uV",
    include_channels: Sequence[str] | None = None,
    exclude_channels: Sequence[str] | None = None,
    start_seconds: float | None = None,
    max_seconds: float | None = None,
    chunk_seconds: float | None = None,
    chunk_overlap_seconds: float = 0.0,
    coords: bool | np.ndarray | None = None,
    allow_non_eeg: bool = False,
    verbose: str = "ERROR",
) -> Iterator[SourceRecord]:
    """Yield one :class:`SourceRecord` per MNE-readable file.

    The recording is not spatially interpolated.  If a montage is present, its
    channel coordinates are attached; otherwise the shard writer resolves the
    standard 10-20/10-10 names.  Use ``reference_type="unknown"`` for files
    that are already referenced; use ``"average"`` only for raw monopolar data.

    ``chunk_seconds`` bounds peak memory for multi-hour high-density files
    (HBN/TDBrain/LEMON): each chunk is read and handed to the writer before the
    next is materialized.  Set it to a multiple of the Layer-2 window; chunks
    are independent records, so a tiny filter transient at a boundary can cost
    at most one QC window.
    """
    if chunk_seconds is not None:
        chunk_seconds = float(chunk_seconds)
        if chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if not 0.0 <= float(chunk_overlap_seconds) < chunk_seconds:
            raise ValueError("chunk_overlap_seconds must be in [0, chunk_seconds)")
    scale = unit_scale_from_name(units)
    mne_units = units if isinstance(units, str) else "uV"
    for raw_path in paths:
        path = Path(raw_path)
        raw = _read_mne_raw(path, verbose=verbose)
        # Prefer the file's subject_info; only override it when the caller
        # supplied a constant ID or an explicit regex.
        subject_hint = subject_id
        if subject_regex is not None:
            subject_hint = _subject_from_path(path, subject_regex, subject_id)
        if chunk_seconds is None:
            yield _record_from_mne_raw(
                raw,
                path,
                dataset_id=dataset_id,
                subject_id=subject_hint,
                session_id=session_id,
                reference_type=reference_type,
                unit_scale=scale,
                mne_units=mne_units,
                include_channels=include_channels,
                exclude_channels=exclude_channels,
                start_seconds=start_seconds,
                max_seconds=max_seconds,
                coords=coords,
                allow_non_eeg=allow_non_eeg,
            )
            continue

        sfreq = float(raw.info["sfreq"])
        # MNE treats tmax as the last sample time, i.e. (n_times - 1) / sfreq.
        duration = max(0.0, (raw.n_times - 1) / sfreq)
        total_start = max(0.0, float(start_seconds or 0.0))
        total_stop = duration if max_seconds is None else min(
            duration, total_start + float(max_seconds)
        )
        if total_start >= total_stop:
            raise ValueError(f"empty MNE crop for {path}")
        base_session = session_id or _mne_subject_session(raw, path)[1]
        offset = total_start
        index = 0
        while offset < total_stop - 1e-9:
            stop = min(total_stop, offset + chunk_seconds)
            chunk_raw = raw.copy().crop(
                tmin=offset, tmax=stop, include_tmax=False, verbose="ERROR"
            )
            yield _record_from_mne_raw(
                chunk_raw,
                path,
                dataset_id=dataset_id,
                subject_id=subject_hint,
                session_id=f"{base_session}-chunk{index:04d}",
                reference_type=reference_type,
                unit_scale=scale,
                mne_units=mne_units,
                include_channels=include_channels,
                exclude_channels=exclude_channels,
                start_seconds=None,
                max_seconds=None,
                coords=coords,
                allow_non_eeg=allow_non_eeg,
            )
            index += 1
            offset = stop - float(chunk_overlap_seconds)
            if stop >= total_stop - 1e-9:
                break


def iter_moabb_records(
    dataset: Any,
    *,
    dataset_id: str,
    subjects: Sequence[Any] | None = None,
    reference_type: str = "unknown",
    units: str | float | None = "uV",
    include_channels: Sequence[str] | None = None,
    exclude_channels: Sequence[str] | None = None,
    max_seconds: float | None = None,
    coords: bool | np.ndarray | None = None,
) -> Iterator[SourceRecord]:
    """Yield continuous MNE recordings from a MOABB dataset object.

    MOABB's ``get_data`` return shape is
    ``subject -> session -> run -> Raw``.  No labels/events are consumed here:
    the first batch is pretraining-only.
    """
    if not hasattr(dataset, "get_data"):
        raise TypeError("MOABB dataset must provide get_data(subjects=...)")
    scale = unit_scale_from_name(units)
    mne_units = units if isinstance(units, str) else "uV"
    data = dataset.get_data(subjects=list(subjects)) if subjects is not None else dataset.get_data()
    for subject, sessions in data.items():
        for session, runs in sessions.items():
            for run, raw in runs.items():
                path = Path(str(getattr(raw, "filenames", [f"{subject}-{session}-{run}"])[0]))
                yield _record_from_mne_raw(
                    raw,
                    path,
                    dataset_id=dataset_id,
                    subject_id=str(subject),
                    session_id=str(session),
                    reference_type=reference_type,
                    unit_scale=scale,
                    mne_units=mne_units,
                    include_channels=include_channels,
                    exclude_channels=exclude_channels,
                    max_seconds=max_seconds,
                    coords=coords,
                )


# ---------------------------------------------------------------------------
# FieldTrip .mat
# ---------------------------------------------------------------------------


def _load_mat(path: Path) -> Mapping[str, Any]:
    try:
        import scipy.io as sio
    except ImportError as error:  # pragma: no cover - scipy is a base dependency
        raise ImportError("reading FieldTrip .mat files requires scipy") from error
    try:
        return sio.loadmat(
            path,
            simplify_cells=True,
            squeeze_me=True,
            struct_as_record=False,
        )
    except NotImplementedError as error:
        try:
            import mat73
        except ImportError:
            raise ImportError(
                f"{path} is MATLAB v7.3; install mat73 or resave it with scipy"
            ) from error
        return mat73.loadmat(path)


def _fieldtrip_struct(mat: Mapping[str, Any]) -> Mapping[str, Any]:
    if "data" in mat and isinstance(mat["data"], Mapping):
        return mat["data"]
    if len(mat) == 1:
        only = next(iter(mat.values()))
        if isinstance(only, Mapping):
            return only
    return mat


def _fieldtrip_labels(struct: Mapping[str, Any], channel_names: Sequence[str] | None) -> tuple[str, ...]:
    labels = struct.get("label")
    if labels is None:
        labels = struct.get("labels")
    names = _string_list(labels)
    if not names:
        names = tuple(str(n) for n in (channel_names or ()))
    if not names:
        raise ValueError("FieldTrip struct has no label field; pass channel_names")
    return names


def _as_trials(value: Any) -> list[np.ndarray]:
    if value is None:
        return []
    if isinstance(value, np.ndarray) and value.dtype != object:
        if value.ndim == 2:
            return [value]
        if value.ndim == 3:
            return [value[i] for i in range(value.shape[0])]
        if value.ndim == 1:
            return [value]
    if isinstance(value, np.ndarray) and value.dtype == object:
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out: list[np.ndarray] = []
        for item in value:
            arr = np.asarray(item)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim == 2:
                out.append(arr)
        return out
    arr = np.asarray(value)
    if arr.ndim == 2:
        return [arr]
    if arr.ndim == 3:
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(f"cannot interpret FieldTrip trial field shape {arr.shape}")


def iter_fieldtrip_records(
    paths: Iterable[str | Path],
    *,
    dataset_id: str,
    subject_id: str | None = None,
    session_id: str = "ses-01",
    subject_regex: str | None = None,
    reference_type: str = "unknown",
    units: str | float | None = "uV",
    channel_names: Sequence[str] | None = None,
    concat_trials: bool = True,
    coords: bool | np.ndarray | None = None,
    max_trials: int | None = None,
) -> Iterator[SourceRecord]:
    """Yield recordings from FieldTrip ``.mat`` structs.

    A FieldTrip file can contain one continuous trial or many epoched trials.
    The default ``concat_trials=True`` concatenates a file's trials into one
    signal so a 5 s Layer-2 window can be formed from short epochs; set it to
    ``False`` to preserve trial boundaries (the Layer-1 runner will then skip
    trials shorter than the configured window).  Trial-boundary concatenation
    is a pragmatic pretraining choice, not a substitute for continuous data.
    """
    scale = unit_scale_from_name(units)
    for raw_path in paths:
        path = Path(raw_path)
        mat = _load_mat(path)
        struct = _fieldtrip_struct(mat)
        names = _fieldtrip_labels(struct, channel_names)
        fs = struct.get("fsample", struct.get("fs", struct.get("srate")))
        if fs is None:
            raise ValueError(f"{path}: FieldTrip struct is missing fsample/fs/srate")
        sfreq = float(np.asarray(fs).reshape(-1)[0])
        trials = _as_trials(struct.get("trial", struct.get("data")))
        if max_trials is not None:
            trials = trials[: int(max_trials)]
        if not trials:
            continue

        subject = _subject_from_path(path, subject_regex, subject_id)
        if concat_trials:
            signals = []
            for trial in trials:
                arr = _coerce_signal(trial, scale)
                if arr.shape[0] != len(names):
                    if arr.shape[1] == len(names):
                        arr = arr.T
                    else:
                        raise ValueError(
                            f"{path}: trial has {arr.shape[0]} channels, labels={len(names)}"
                        )
                signals.append(arr)
            signal = np.concatenate(signals, axis=1)
            chosen_coords = coords if isinstance(coords, np.ndarray) else None
            yield SourceRecord(
                signal=signal,
                channel_names=names,
                sfreq=sfreq,
                dataset_id=dataset_id,
                subject_id=subject,
                session_id=session_id,
                reference_type=reference_type,
                coords=chosen_coords,
            )
        else:
            for index, trial in enumerate(trials):
                arr = _coerce_signal(trial, scale)
                if arr.shape[1] == len(names) and arr.shape[0] != len(names):
                    arr = arr.T
                if arr.shape[0] != len(names):
                    raise ValueError(
                        f"{path}: trial {index} has {arr.shape[0]} channels, labels={len(names)}"
                    )
                chosen_coords = coords if isinstance(coords, np.ndarray) else None
                yield SourceRecord(
                    signal=arr,
                    channel_names=names,
                    sfreq=sfreq,
                    dataset_id=dataset_id,
                    subject_id=subject,
                    session_id=f"{session_id}-trial{index:04d}",
                    reference_type=reference_type,
                    coords=chosen_coords,
                )


# ---------------------------------------------------------------------------
# TorchEEG
# ---------------------------------------------------------------------------


def _dataset_attr(dataset: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(dataset, name):
            value = getattr(dataset, name)
            if value is not None:
                return value
    return default


def _torcheeg_sample_signal(sample: Any) -> Any:
    if isinstance(sample, Mapping):
        for key in ("eeg", "signal", "x", "X"):
            if key in sample:
                return sample[key]
        raise ValueError("TorchEEG sample mapping has no eeg/signal/X field")
    if isinstance(sample, (tuple, list)):
        if not sample:
            raise ValueError("empty TorchEEG sample")
        return sample[0]
    return sample


def iter_torcheeg_records(
    dataset: Any,
    *,
    dataset_id: str,
    subject_id: str,
    session_id: str = "ses-01",
    channel_names: Sequence[str] | None = None,
    sfreq: float | None = None,
    reference_type: str = "unknown",
    units: str | float | None = "uV",
    concat_trials: bool = True,
    max_samples: int | None = None,
    coords: bool | np.ndarray | None = None,
) -> Iterator[SourceRecord]:
    """Yield samples from an already-constructed TorchEEG dataset.

    TorchEEG datasets are usually epoched (1-4 s), not continuous.  The default
    concatenates their epochs to make pretraining windows; set
    ``concat_trials=False`` and use a shorter Layer-2 window when trial
    boundaries matter.  Channel names and sampling rate are read from common
    TorchEEG attributes when not supplied explicitly.
    """
    scale = unit_scale_from_name(units)
    names = _string_list(channel_names)
    if not names:
        names = _string_list(
            _dataset_attr(
                dataset,
                ("channels", "channel_names", "eeg_channel_names", "channel_list"),
            )
        )
    if not names:
        raise ValueError("TorchEEG source requires channel_names or dataset.channels")
    rate = sfreq
    if rate is None:
        rate = _dataset_attr(dataset, ("sampling_rate", "sfreq", "sample_rate"))
    if rate is None:
        raise ValueError("TorchEEG source requires sfreq or dataset.sampling_rate")
    rate = float(rate)

    n = len(dataset) if hasattr(dataset, "__len__") else None
    if n is None:
        raise TypeError("TorchEEG dataset must implement __len__")
    if max_samples is not None:
        n = min(n, int(max_samples))

    buffers: list[np.ndarray] = []
    for index in range(n):
        sample = dataset[index]
        signal = _coerce_signal(_torcheeg_sample_signal(sample), scale)
        if signal.shape[0] != len(names):
            if signal.shape[1] == len(names):
                signal = signal.T
            else:
                raise ValueError(
                    f"TorchEEG sample {index} has {signal.shape[0]} channels, "
                    f"expected {len(names)}"
                )
        if concat_trials:
            buffers.append(signal)
        else:
            chosen_coords = coords if isinstance(coords, np.ndarray) else None
            yield SourceRecord(
                signal=signal,
                channel_names=tuple(names),
                sfreq=rate,
                dataset_id=dataset_id,
                subject_id=subject_id,
                session_id=f"{session_id}-sample{index:05d}",
                reference_type=reference_type,
                coords=chosen_coords,
            )

    if concat_trials and buffers:
        chosen_coords = coords if isinstance(coords, np.ndarray) else None
        yield SourceRecord(
            signal=np.concatenate(buffers, axis=1),
            channel_names=tuple(names),
            sfreq=rate,
            dataset_id=dataset_id,
            subject_id=subject_id,
            session_id=session_id,
            reference_type=reference_type,
            coords=chosen_coords,
        )


# ---------------------------------------------------------------------------
# Braindecode
# ---------------------------------------------------------------------------


def _braindecode_metadata(dataset: Any) -> Any:
    if hasattr(dataset, "get_metadata"):
        try:
            return dataset.get_metadata()
        except Exception:
            return None
    return None


def _metadata_value(meta: Any, row: int, names: Sequence[str], default: str) -> str:
    if meta is None:
        return default
    try:
        if hasattr(meta, "iloc"):
            if row >= len(meta):
                return default
            record = meta.iloc[row]
            for name in names:
                if name in record and str(record[name]) not in ("", "nan", "None"):
                    return str(record[name])
        elif isinstance(meta, Mapping):
            for name in names:
                if name in meta:
                    value = meta[name]
                    return str(value[row] if hasattr(value, "__getitem__") else value)
    except Exception:
        pass
    return default


def _braindecode_raw_records(dataset: Any, **kwargs: Any) -> Iterator[SourceRecord]:
    meta = _braindecode_metadata(dataset)
    subdatasets = list(getattr(dataset, "datasets", []) or [])
    for index, sub in enumerate(subdatasets):
        raw = getattr(sub, "raw", None)
        if raw is None:
            continue
        description = getattr(sub, "description", {})
        subject = None
        if hasattr(description, "get"):
            subject = description.get("subject") or description.get("subject_id")
        subject = str(subject) if subject not in (None, "") else f"sub-{index:04d}"
        path = Path(str(getattr(raw, "filenames", [f"{subject}.raw"])[0]))
        yield _record_from_mne_raw(
            raw,
            path,
            dataset_id=kwargs["dataset_id"],
            subject_id=kwargs.get("subject_id") or subject,
            session_id=kwargs.get("session_id"),
            reference_type=kwargs.get("reference_type", "unknown"),
            unit_scale=unit_scale_from_name(kwargs.get("units", "uV")),
            mne_units=kwargs.get("units") if isinstance(kwargs.get("units"), str) else "uV",
            include_channels=kwargs.get("include_channels"),
            exclude_channels=kwargs.get("exclude_channels"),
            max_seconds=kwargs.get("max_seconds"),
            coords=kwargs.get("coords"),
        )


def iter_braindecode_records(
    dataset: Any,
    *,
    dataset_id: str,
    subject_id: str | None = None,
    session_id: str | None = None,
    channel_names: Sequence[str] | None = None,
    sfreq: float | None = None,
    reference_type: str = "unknown",
    units: str | float | None = "uV",
    use_raw: bool = True,
    concat_windows: bool = True,
    max_windows: int | None = None,
    include_channels: Sequence[str] | None = None,
    exclude_channels: Sequence[str] | None = None,
    coords: bool | np.ndarray | None = None,
) -> Iterator[SourceRecord]:
    """Yield continuous raw runs from a Braindecode dataset when available.

    ``BaseConcatDataset`` objects expose their source ``raw`` runs.  The
    adapter prefers those runs, because pretraining needs continuous signals
    and the dataset's window tensors may already have model-specific
    normalization.  If ``use_raw=False`` or no raw runs exist, it falls back to
    the dataset's ``(X, y, ind)`` windows and concatenates them when requested.
    """
    if use_raw and getattr(dataset, "datasets", None):
        emitted = False
        for record in _braindecode_raw_records(
            dataset,
            dataset_id=dataset_id,
            subject_id=subject_id,
            session_id=session_id,
            reference_type=reference_type,
            units=units,
            include_channels=include_channels,
            exclude_channels=exclude_channels,
            coords=coords,
        ):
            emitted = True
            yield record
        if emitted:
            return

    scale = unit_scale_from_name(units)
    names = _string_list(channel_names)
    if not names:
        subdatasets = list(getattr(dataset, "datasets", []) or [])
        for sub in subdatasets:
            raw = getattr(sub, "raw", None)
            if raw is not None and getattr(raw, "ch_names", None):
                names = _string_list(raw.ch_names)
                break
    if not names:
        raise ValueError("Braindecode source requires channel_names")
    names = _pick_channel_names(names, include_channels, exclude_channels)
    rate = sfreq
    if rate is None:
        subdatasets = list(getattr(dataset, "datasets", []) or [])
        for sub in subdatasets:
            raw = getattr(sub, "raw", None)
            if raw is not None:
                rate = float(raw.info["sfreq"])
                break
    if rate is None:
        raise ValueError("Braindecode source requires sfreq")
    rate = float(rate)

    n = len(dataset) if hasattr(dataset, "__len__") else 0
    if max_windows is not None:
        n = min(n, int(max_windows))
    meta = _braindecode_metadata(dataset)
    buffers: list[np.ndarray] = []
    for index in range(n):
        item = dataset[index]
        if not isinstance(item, (tuple, list)) or not item:
            raise ValueError("Braindecode dataset item must be (X, y, ind)")
        signal = _coerce_signal(item[0], scale)
        if signal.shape[0] != len(names):
            # ``X`` is normally (channels, time), but some collators transpose.
            if signal.shape[1] == len(names):
                signal = signal.T
            else:
                raise ValueError(
                    f"Braindecode window {index} has {signal.shape[0]} channels, "
                    f"expected {len(names)}"
                )
        subject = subject_id or _metadata_value(
            meta, index, ("subject", "subject_id"), f"sub-{index:04d}"
        )
        if concat_windows:
            buffers.append(signal)
        else:
            chosen_coords = coords if isinstance(coords, np.ndarray) else None
            yield SourceRecord(
                signal=signal,
                channel_names=tuple(names),
                sfreq=rate,
                dataset_id=dataset_id,
                subject_id=subject,
                session_id=f"{session_id or 'ses-01'}-win{index:05d}",
                reference_type=reference_type,
                coords=chosen_coords,
            )

    if concat_windows and buffers:
        chosen_coords = coords if isinstance(coords, np.ndarray) else None
        yield SourceRecord(
            signal=np.concatenate(buffers, axis=1),
            channel_names=tuple(names),
            sfreq=rate,
            dataset_id=dataset_id,
            subject_id=subject_id or "sub-0000",
            session_id=session_id or "ses-01",
            reference_type=reference_type,
            coords=chosen_coords,
        )
