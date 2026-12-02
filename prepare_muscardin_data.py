#!/usr/bin/env python3
"""Prepare time-expanded Muscardinus recordings for review and training.

The source recordings used by this project are believed to have been stored at
10x time expansion: a WAV declared as 25 kHz represents audio captured at about
250 kHz.  This module detects candidate Muscardinus bursts in the stored
representation, restores the original time scale, band-pass filters the
restored audio, and writes fixed-length crops without modifying the sources.

Automatic detections are proposals, not ground-truth annotations.  A reviewed
CSV can be supplied with ``--annotations`` to override them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy import signal


DEFAULT_CLASS_NAME = "Muscardinus avellanarius_Muscardin"
SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg"}
VIRIDIS_STOPS = np.array(
    [
        (68, 1, 84),
        (59, 82, 139),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class Annotation:
    """One manually reviewed burst interval in stored-audio seconds."""

    filename: str
    start_seconds: float
    end_seconds: float
    confidence: str = "reviewed"


@dataclass(frozen=True)
class Candidate:
    """One automatically detected candidate interval."""

    rank: int
    window_start_seconds: float
    window_end_seconds: float
    burst_start_seconds: float
    burst_end_seconds: float
    center_seconds: float
    band_snr_db: float
    robust_z: float
    sweep_hz_per_second: float


@dataclass(frozen=True)
class DetectionAnalysis:
    """Candidate detections and their global baseline statistics."""

    candidates: tuple[Candidate, ...]
    baseline_db: float
    mad_db: float


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def discover_audio_files(input_path: Path) -> tuple[Path, list[Path]]:
    """Return the discovery root and supported audio files below it."""

    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"unsupported audio extension: {input_path.suffix}")
        return input_path.parent, [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"input does not exist: {input_path}")

    files = sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(f"no supported audio files found below {input_path}")
    return input_path, files


def load_mono_audio(path: Path) -> tuple[np.ndarray, int, str]:
    """Load an audio file as float32 mono while retaining its subtype."""

    info = sf.info(path)
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(samples, axis=1, dtype=np.float32)
    if mono.size == 0:
        raise ValueError(f"audio file is empty: {path}")
    if not np.all(np.isfinite(mono)):
        raise ValueError(f"audio contains non-finite samples: {path}")
    return mono, int(sample_rate), info.subtype


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values.astype(np.float64, copy=True)
    if width > values.size:
        return np.array([float(np.mean(values))], dtype=np.float64)
    cumulative = np.cumsum(np.insert(values.astype(np.float64), 0, 0.0))
    return (cumulative[width:] - cumulative[:-width]) / width


def _weighted_sweep_slope(
    times: np.ndarray,
    frequencies: np.ndarray,
    band_power: np.ndarray,
) -> float:
    """Estimate the dominant frequency trend inside one candidate window."""

    if times.size < 2 or band_power.shape[1] < 2:
        return 0.0
    weights = np.sum(band_power, axis=0)
    valid = weights > np.finfo(np.float64).tiny
    if np.count_nonzero(valid) < 2:
        return 0.0

    centroids = np.sum(band_power[:, valid] * frequencies[:, None], axis=0)
    centroids /= weights[valid]
    centered_times = times[valid] - np.average(times[valid], weights=weights[valid])
    denominator = np.sum(weights[valid] * centered_times**2)
    if denominator <= np.finfo(np.float64).tiny:
        return 0.0
    centered_freqs = centroids - np.average(centroids, weights=weights[valid])
    return float(np.sum(weights[valid] * centered_times * centered_freqs) / denominator)


def _close_short_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Close false runs no longer than ``max_gap_frames`` inside a mask."""

    if max_gap_frames <= 0 or not np.any(mask):
        return mask
    closed = mask.copy()
    true_indices = np.flatnonzero(mask)
    for left, right in zip(true_indices[:-1], true_indices[1:]):
        gap = right - left - 1
        if 0 < gap <= max_gap_frames:
            closed[left + 1 : right] = True
    return closed


def _refine_burst_interval(
    frame_times: np.ndarray,
    frame_db: np.ndarray,
    candidate_start: float,
    candidate_end: float,
    baseline_db: float,
    mad_db: float,
    frame_duration: float,
    gap_seconds: float,
) -> tuple[float, float]:
    """Expand a candidate window over nearby high-energy frames."""

    padding = max((candidate_end - candidate_start) / 2.0, frame_duration)
    search_start = max(0.0, candidate_start - padding)
    search_end = candidate_end + padding
    in_search = (frame_times >= search_start) & (frame_times <= search_end)
    search_indices = np.flatnonzero(in_search)
    if search_indices.size == 0:
        return candidate_start, candidate_end

    threshold_db = baseline_db + max(6.0, 3.0 * mad_db)
    active = frame_db[search_indices] >= threshold_db
    hop_seconds = float(np.median(np.diff(frame_times))) if frame_times.size > 1 else frame_duration
    active = _close_short_gaps(active, int(round(gap_seconds / hop_seconds)))
    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return candidate_start, candidate_end

    groups: list[np.ndarray] = []
    boundaries = np.flatnonzero(np.diff(active_indices) > 1) + 1
    for group in np.split(active_indices, boundaries):
        absolute = search_indices[group]
        group_start = frame_times[absolute[0]] - frame_duration / 2.0
        group_end = frame_times[absolute[-1]] + frame_duration / 2.0
        if group_end >= candidate_start and group_start <= candidate_end:
            groups.append(absolute)
    if not groups:
        return candidate_start, candidate_end

    best = max(groups, key=lambda group: float(np.sum(frame_db[group] - threshold_db)))
    start = max(0.0, float(frame_times[best[0]] - frame_duration / 2.0))
    end = float(frame_times[best[-1]] + frame_duration / 2.0)
    return start, max(start + frame_duration, end)


def detect_burst_candidates(
    samples: np.ndarray,
    sample_rate: int,
    band_low_hz: float = 1200.0,
    band_high_hz: float = 3000.0,
    window_seconds: float = 3.0,
    candidate_count: int = 3,
    min_separation_seconds: float = 4.0,
    frame_length: int = 2048,
    hop_length: int = 256,
    refinement_gap_seconds: float = 0.25,
) -> DetectionAnalysis:
    """Find frequency-band energy peaks in the stored/time-expanded audio.

    Ranking uses energy SNR relative to the file-wide median.  ``robust_z`` and
    the base-band frequency sweep slope are emitted as review diagnostics; they
    are deliberately not presented as calibrated probabilities.
    """

    if samples.ndim != 1:
        raise ValueError("burst detection expects mono audio")
    if candidate_count < 1:
        raise ValueError("candidate_count must be at least one")
    nyquist = sample_rate / 2.0
    if not 0 < band_low_hz < band_high_hz < nyquist:
        raise ValueError(
            f"detection band must satisfy 0 < low < high < Nyquist ({nyquist:g} Hz)"
        )

    frame_length = min(int(frame_length), int(samples.size))
    if frame_length < 16:
        raise ValueError("audio is too short for burst detection")
    hop_length = min(int(hop_length), frame_length)
    noverlap = frame_length - hop_length
    frequencies, frame_times, power = signal.spectrogram(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=noverlap,
        nfft=frame_length,
        detrend=False,
        scaling="spectrum",
        mode="psd",
    )
    band_mask = (frequencies >= band_low_hz) & (frequencies <= band_high_hz)
    if not np.any(band_mask):
        raise ValueError("detection band contains no FFT bins")

    band_power = power[band_mask].astype(np.float64, copy=False)
    band_track = np.mean(band_power, axis=0)
    tiny = max(float(np.max(band_track)) * 1e-15, np.finfo(np.float64).tiny)
    frame_db = 10.0 * np.log10(np.maximum(band_track, tiny))
    frame_duration = frame_length / sample_rate
    hop_seconds = hop_length / sample_rate
    window_frames = max(1, int(round(window_seconds / hop_seconds)))
    window_frames = min(window_frames, band_track.size)
    moving_power = _moving_average(band_track, window_frames)
    moving_db = 10.0 * np.log10(np.maximum(moving_power, tiny))
    baseline_db = float(np.median(moving_db))
    raw_mad_db = float(np.median(np.abs(moving_db - baseline_db)))
    mad_db = max(1.4826 * raw_mad_db, 1e-6)

    first_times = frame_times[: moving_db.size]
    last_times = frame_times[window_frames - 1 :]
    centers = (first_times + last_times) / 2.0
    actual_window_seconds = max(window_seconds, frame_duration)
    order = np.argsort(moving_db)[::-1]
    selected: list[int] = []
    for index in order:
        center = float(centers[index])
        if all(abs(center - float(centers[chosen])) >= min_separation_seconds for chosen in selected):
            selected.append(int(index))
        if len(selected) >= candidate_count:
            break

    candidates: list[Candidate] = []
    band_frequencies = frequencies[band_mask]
    for rank, index in enumerate(selected, start=1):
        center = float(centers[index])
        window_start = max(0.0, center - actual_window_seconds / 2.0)
        window_end = min(samples.size / sample_rate, center + actual_window_seconds / 2.0)
        burst_start, burst_end = _refine_burst_interval(
            frame_times,
            frame_db,
            window_start,
            window_end,
            baseline_db,
            mad_db,
            frame_duration,
            refinement_gap_seconds,
        )

        frame_start = int(index)
        frame_stop = min(frame_start + window_frames, band_power.shape[1])
        slope = _weighted_sweep_slope(
            frame_times[frame_start:frame_stop],
            band_frequencies,
            band_power[:, frame_start:frame_stop],
        )
        snr_db = float(moving_db[index] - baseline_db)
        candidates.append(
            Candidate(
                rank=rank,
                window_start_seconds=window_start,
                window_end_seconds=window_end,
                burst_start_seconds=burst_start,
                burst_end_seconds=burst_end,
                center_seconds=(burst_start + burst_end) / 2.0,
                band_snr_db=snr_db,
                robust_z=snr_db / mad_db,
                sweep_hz_per_second=slope,
            )
        )

    return DetectionAnalysis(tuple(candidates), baseline_db, mad_db)


def restore_time_scale(
    samples: np.ndarray,
    declared_sample_rate: int,
    time_expansion_factor: float,
    target_sample_rate: int,
) -> np.ndarray:
    """Restore time-expanded PCM and resample to ``target_sample_rate``.

    The time factor changes the *interpretation* of the existing PCM samples;
    it does not first upsample the declared-rate, slowed recording.  For a 25
    kHz file and factor 10, the effective source rate is 250 kHz.
    """

    if samples.ndim != 1:
        raise ValueError("time restoration expects mono audio")
    if declared_sample_rate <= 0 or target_sample_rate <= 0 or time_expansion_factor <= 0:
        raise ValueError("sample rates and time expansion factor must be positive")

    effective_sample_rate = declared_sample_rate * time_expansion_factor
    if math.isclose(effective_sample_rate, target_sample_rate, rel_tol=0.0, abs_tol=1e-9):
        return samples.astype(np.float32, copy=True)

    ratio = Fraction(target_sample_rate / effective_sample_rate).limit_denominator(100_000)
    restored = signal.resample_poly(samples, ratio.numerator, ratio.denominator)
    expected_length = int(round(samples.size * target_sample_rate / effective_sample_rate))
    if restored.size > expected_length:
        restored = restored[:expected_length]
    elif restored.size < expected_length:
        restored = np.pad(restored, (0, expected_length - restored.size))
    return restored.astype(np.float32, copy=False)


def bandpass_filter(
    samples: np.ndarray,
    sample_rate: int,
    low_cut_hz: float,
    high_cut_hz: float,
    order: int = 6,
) -> np.ndarray:
    """Apply a zero-phase Butterworth high/low/band-pass filter."""

    if order < 1:
        raise ValueError("filter order must be at least one")
    nyquist = sample_rate / 2.0
    high_cut_hz = min(float(high_cut_hz), nyquist)
    low_cut_hz = float(low_cut_hz)
    if low_cut_hz < 0 or high_cut_hz < 0 or low_cut_hz >= nyquist:
        raise ValueError(f"filter cutoffs must be between 0 and Nyquist ({nyquist:g} Hz)")
    if high_cut_hz and low_cut_hz >= high_cut_hz:
        raise ValueError("low cutoff must be lower than high cutoff")

    if low_cut_hz > 0 and 0 < high_cut_hz < nyquist:
        sos = signal.butter(order, [low_cut_hz, high_cut_hz], btype="bandpass", fs=sample_rate, output="sos")
    elif low_cut_hz > 0:
        sos = signal.butter(order, low_cut_hz, btype="highpass", fs=sample_rate, output="sos")
    elif 0 < high_cut_hz < nyquist:
        sos = signal.butter(order, high_cut_hz, btype="lowpass", fs=sample_rate, output="sos")
    else:
        return samples.astype(np.float32, copy=True)

    try:
        filtered = signal.sosfiltfilt(sos, samples)
    except ValueError:
        filtered = signal.sosfilt(sos, samples)
    return filtered.astype(np.float32, copy=False)


def crop_around_center(
    samples: np.ndarray,
    sample_rate: int,
    center_seconds: float,
    duration_seconds: float,
) -> tuple[np.ndarray, float, float]:
    """Return an exact-length crop, zero-padding at source boundaries."""

    output_length = int(round(duration_seconds * sample_rate))
    if output_length < 1:
        raise ValueError("crop duration is too short")
    center_sample = int(round(center_seconds * sample_rate))
    requested_start = center_sample - output_length // 2
    requested_end = requested_start + output_length
    source_start = max(0, requested_start)
    source_end = min(samples.size, requested_end)
    crop = np.zeros(output_length, dtype=np.float32)
    destination_start = source_start - requested_start
    destination_end = destination_start + max(0, source_end - source_start)
    if source_end > source_start:
        crop[destination_start:destination_end] = samples[source_start:source_end]
    return crop, requested_start / sample_rate, requested_end / sample_rate


def apply_fade(samples: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    """Apply a short cosine fade to prevent clicks at crop boundaries."""

    fade_samples = min(int(round(fade_ms * sample_rate / 1000.0)), samples.size // 2)
    if fade_samples <= 0:
        return samples
    result = samples.copy()
    fade_in = np.sin(np.linspace(0.0, math.pi / 2.0, fade_samples, endpoint=True)) ** 2
    result[:fade_samples] *= fade_in
    result[-fade_samples:] *= fade_in[::-1]
    return result


def peak_normalize(samples: np.ndarray, target_dbfs: float | None) -> tuple[np.ndarray, float]:
    """Optionally peak-normalize, returning samples and applied gain in dB."""

    if target_dbfs is None:
        return samples, 0.0
    if target_dbfs > 0:
        raise ValueError("normalization target must be 0 dBFS or lower")
    peak = float(np.max(np.abs(samples)))
    if peak <= np.finfo(np.float32).tiny:
        return samples, 0.0
    target_peak = 10.0 ** (target_dbfs / 20.0)
    gain = target_peak / peak
    return (samples * gain).astype(np.float32), 20.0 * math.log10(gain)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int, overwrite: bool) -> None:
    """Write a PCM-16 WAV without silently replacing an existing crop."""

    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists (use --overwrite): {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(samples, -1.0, 1.0), sample_rate, subtype="PCM_16", format="WAV")


def _viridis_rgb(values: np.ndarray) -> np.ndarray:
    """Map normalized values to a compact approximation of viridis."""

    positions = np.clip(values, 0.0, 1.0) * (len(VIRIDIS_STOPS) - 1)
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, len(VIRIDIS_STOPS) - 1)
    fraction = (positions - lower)[..., None]
    colors = VIRIDIS_STOPS[lower] * (1.0 - fraction) + VIRIDIS_STOPS[upper] * fraction
    return np.rint(colors).astype(np.uint8)


def _load_plot_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def render_spectrogram(
    path: Path,
    samples: np.ndarray,
    sample_rate: int,
    title: str,
    size: tuple[int, int] = (1200, 700),
    dynamic_range_db: float = 80.0,
    overwrite: bool = False,
) -> None:
    """Render a labeled linear-frequency spectrogram with existing dependencies."""

    if path.exists() and not overwrite:
        raise FileExistsError(f"spectrogram already exists (use --overwrite): {path}")
    width, height = size
    if width < 400 or height < 300:
        raise ValueError("spectrogram size must be at least 400x300")
    if samples.size < 16:
        raise ValueError("audio is too short to render a spectrogram")

    frame_length = min(2048, samples.size)
    hop_length = min(512, frame_length)
    frequencies, times, power = signal.spectrogram(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
        nfft=frame_length,
        detrend=False,
        scaling="spectrum",
        mode="psd",
    )
    tiny = max(float(np.max(power)) * 1e-15, np.finfo(np.float64).tiny)
    power_db = 10.0 * np.log10(np.maximum(power, tiny))
    upper_db = float(np.percentile(power_db, 99.8))
    lower_db = upper_db - dynamic_range_db
    normalized = np.clip((power_db - lower_db) / dynamic_range_db, 0.0, 1.0)
    pixels = _viridis_rgb(np.flipud(normalized))

    background = (9, 12, 18)
    grid_color = (74, 82, 94)
    text_color = (225, 230, 238)
    canvas = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(canvas)
    title_font = _load_plot_font(max(14, height // 38))
    label_font = _load_plot_font(max(11, height // 55))
    tick_font = _load_plot_font(max(10, height // 65))

    left = max(72, width // 13)
    top = max(48, height // 14)
    right = width - max(100, width // 11)
    bottom = height - max(65, height // 10)
    plot_width = right - left
    plot_height = bottom - top
    spectrogram_image = Image.fromarray(pixels, mode="RGB").resize(
        (plot_width, plot_height), Image.Resampling.BILINEAR
    )
    canvas.paste(spectrogram_image, (left, top))

    duration = samples.size / sample_rate
    nyquist_khz = sample_rate / 2000.0
    for tick in range(6):
        fraction = tick / 5.0
        x = int(round(left + fraction * plot_width))
        y = int(round(bottom - fraction * plot_height))
        draw.line((x, top, x, bottom), fill=grid_color, width=1)
        draw.line((left, y, right, y), fill=grid_color, width=1)
        time_label = f"{duration * fraction:.2f}"
        frequency_label = f"{nyquist_khz * fraction:.1f}"
        draw.text((x, bottom + 8), time_label, fill=text_color, font=tick_font, anchor="ma")
        draw.text((left - 8, y), frequency_label, fill=text_color, font=tick_font, anchor="rm")

    draw.rectangle((left, top, right, bottom), outline=text_color, width=1)
    draw.text((left, 12), f"{title} - {sample_rate / 1000:g} kHz", fill=text_color, font=title_font)
    draw.text(((left + right) // 2, height - 18), "Time (seconds)", fill=text_color, font=label_font, anchor="ms")
    frequency_label = "Frequency (kHz)"
    label_box = label_font.getbbox(frequency_label)
    label_image = Image.new(
        "RGBA",
        (label_box[2] - label_box[0] + 6, label_box[3] - label_box[1] + 6),
        (0, 0, 0, 0),
    )
    ImageDraw.Draw(label_image).text((3, 3), frequency_label, fill=text_color, font=label_font)
    label_image = label_image.rotate(90, expand=True)
    canvas.paste(label_image, (8, (top + bottom - label_image.height) // 2), label_image)

    colorbar_left = right + 22
    colorbar_right = colorbar_left + max(14, width // 75)
    gradient = np.linspace(1.0, 0.0, plot_height, dtype=np.float32)[:, None]
    gradient_rgb = _viridis_rgb(gradient)
    gradient_rgb = np.repeat(gradient_rgb, colorbar_right - colorbar_left, axis=1)
    canvas.paste(Image.fromarray(gradient_rgb, mode="RGB"), (colorbar_left, top))
    draw.rectangle((colorbar_left, top, colorbar_right, bottom), outline=text_color, width=1)
    draw.text((colorbar_right + 6, top), f"{upper_db:.0f} dB", fill=text_color, font=tick_font, anchor="lm")
    draw.text((colorbar_right + 6, bottom), f"{lower_db:.0f} dB", fill=text_color, font=tick_font, anchor="lm")

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG", compress_level=6)


def load_annotations(path: Path | None) -> dict[str, list[Annotation]]:
    """Read reviewed intervals from a CSV using stored-audio time coordinates."""

    if path is None:
        return {}
    annotations: dict[str, list[Annotation]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"filename", "burst_start_seconds", "burst_end_seconds"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"annotation CSV is missing columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            filename = (row.get("filename") or "").strip()
            if not filename:
                raise ValueError(f"annotation CSV line {line_number} has no filename")
            start = float(row["burst_start_seconds"])
            end = float(row["burst_end_seconds"])
            if start < 0 or end <= start:
                raise ValueError(f"annotation CSV line {line_number} has an invalid interval")
            annotation = Annotation(
                filename=filename,
                start_seconds=start,
                end_seconds=end,
                confidence=(row.get("confidence") or "reviewed").strip(),
            )
            annotations.setdefault(filename, []).append(annotation)
    return annotations


def annotations_for_source(
    annotations: dict[str, list[Annotation]],
    source: Path,
    relative_source: Path,
) -> list[Annotation]:
    """Match annotations by relative path first, then unique basename."""

    relative_key = relative_source.as_posix()
    if relative_key in annotations:
        return annotations[relative_key]
    return annotations.get(source.name, [])


def derive_session_group(filename: str) -> str:
    """Derive recorder/pass/zone/night group from known source filenames."""

    stem = Path(filename).stem
    match = re.match(r"^(?P<session>.+-\d{8})_\d{6}(?:_\d+)?$", stem)
    return match.group("session") if match else stem


def deterministic_group_split(
    group: str,
    ratios: Sequence[float],
    seed: str,
) -> str:
    """Assign a whole source group to a deterministic leakage-safe split."""

    if len(ratios) != 3 or any(ratio < 0 for ratio in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError("split ratios must be three non-negative values summing to one")
    digest = hashlib.sha256(f"{seed}|{group}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    if value < ratios[0]:
        return "train"
    if value < ratios[0] + ratios[1]:
        return "validation"
    return "test"


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, object]]) -> None:
    """Atomically replace a generated CSV manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _event_rows_from_annotations_or_candidates(
    reviewed: list[Annotation],
    analysis: DetectionAnalysis,
    auto_events: int,
) -> list[tuple[float, float, str, str, float, float]]:
    """Return start/end, source, confidence, SNR, and sweep for each crop."""

    if reviewed:
        return [
            (item.start_seconds, item.end_seconds, "annotation", item.confidence, math.nan, math.nan)
            for item in reviewed
        ]
    return [
        (
            item.burst_start_seconds,
            item.burst_end_seconds,
            "automatic",
            "unreviewed",
            item.band_snr_db,
            item.sweep_hz_per_second,
        )
        for item in analysis.candidates[:auto_events]
    ]


def run_pipeline(args: argparse.Namespace) -> tuple[int, int]:
    """Process all selected inputs and return (files processed, crops written)."""

    output_root = args.output.expanduser().resolve()
    input_root, sources = discover_audio_files(args.input)
    sources = [source for source in sources if output_root != source and output_root not in source.parents]
    if not sources:
        raise ValueError("no input audio remains after excluding the output directory")
    if args.limit is not None:
        sources = sources[: args.limit]
    annotations = load_annotations(args.annotations)
    crop_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    clips_dir = output_root / "clips" / args.class_name
    spectrograms_dir = output_root / "spectrograms" / args.class_name
    basename_counts = Counter(source.name for source in sources)
    duplicate_basenames = {name for name, count in basename_counts.items() if count > 1}
    ambiguous_annotations = duplicate_basenames.intersection(annotations)
    if ambiguous_annotations:
        names = ", ".join(sorted(ambiguous_annotations))
        raise ValueError(
            "annotation filenames are ambiguous; use paths relative to the input root for: " + names
        )

    for source_index, source in enumerate(sources, start=1):
        relative_source = source.relative_to(input_root)
        samples, declared_rate, input_subtype = load_mono_audio(source)
        duration_stored = samples.size / declared_rate
        if args.expected_input_rate and declared_rate != args.expected_input_rate:
            raise ValueError(
                f"{source}: declared sample rate {declared_rate} does not match "
                f"--expected-input-rate {args.expected_input_rate}"
            )

        print(f"[{source_index}/{len(sources)}] detecting {relative_source}", flush=True)
        analysis = detect_burst_candidates(
            samples,
            declared_rate,
            band_low_hz=args.detection_band[0],
            band_high_hz=args.detection_band[1],
            window_seconds=args.detection_window,
            candidate_count=args.candidates,
            min_separation_seconds=args.candidate_separation,
        )
        group = derive_session_group(source.name)
        split = (
            deterministic_group_split(group, args.split_ratios, args.split_seed)
            if args.assign_splits
            else ""
        )
        for candidate in analysis.candidates:
            candidate_rows.append(
                {
                    "source_file": str(source),
                    "relative_source": relative_source.as_posix(),
                    "session_group": group,
                    "split": split,
                    "rank": candidate.rank,
                    "window_start_stored_seconds": f"{candidate.window_start_seconds:.6f}",
                    "window_end_stored_seconds": f"{candidate.window_end_seconds:.6f}",
                    "burst_start_stored_seconds": f"{candidate.burst_start_seconds:.6f}",
                    "burst_end_stored_seconds": f"{candidate.burst_end_seconds:.6f}",
                    "band_snr_db": f"{candidate.band_snr_db:.3f}",
                    "robust_z": f"{candidate.robust_z:.3f}",
                    "sweep_hz_per_second": f"{candidate.sweep_hz_per_second:.3f}",
                    "detection_band_low_hz": args.detection_band[0],
                    "detection_band_high_hz": args.detection_band[1],
                }
            )

        reviewed = annotations_for_source(annotations, source, relative_source)
        if args.require_annotations and not reviewed:
            print("  skipped: no reviewed annotation", flush=True)
            continue
        events = _event_rows_from_annotations_or_candidates(reviewed, analysis, args.auto_events)
        if args.detect_only:
            continue

        restored = restore_time_scale(samples, declared_rate, args.time_factor, args.target_rate)
        filtered = bandpass_filter(
            restored,
            args.target_rate,
            args.low_cut,
            args.high_cut,
            order=args.filter_order,
        )
        for event_index, (start, end, origin, confidence, snr_db, sweep) in enumerate(events, start=1):
            if end > duration_stored:
                raise ValueError(
                    f"{source}: burst ends at {end:g}s, beyond stored duration {duration_stored:g}s"
                )
            center_stored = (start + end) / 2.0
            center_restored = center_stored / args.time_factor
            crop, crop_start, crop_end = crop_around_center(
                filtered,
                args.target_rate,
                center_restored,
                args.crop_duration,
            )
            crop = apply_fade(crop, args.target_rate, args.fade_ms)
            crop, gain_db = peak_normalize(crop, args.normalize_dbfs)
            suffix = f"__event{event_index:03d}" if len(events) > 1 else ""
            output_stem = source.stem
            if source.name in duplicate_basenames:
                short_hash = hashlib.sha256(relative_source.as_posix().encode("utf-8")).hexdigest()[:8]
                output_stem = f"{output_stem}__{short_hash}"
            output_path = clips_dir / f"{output_stem}{suffix}.wav"
            write_wav(output_path, crop, args.target_rate, args.overwrite)
            spectrogram_path: Path | None = None
            if args.spectrograms:
                spectrogram_path = spectrograms_dir / f"{output_stem}{suffix}.png"
                render_spectrogram(
                    spectrogram_path,
                    crop,
                    args.target_rate,
                    output_stem + suffix,
                    size=tuple(args.spectrogram_size),
                    dynamic_range_db=args.spectrogram_dynamic_range,
                    overwrite=args.overwrite,
                )
            crop_rows.append(
                {
                    "source_file": str(source),
                    "relative_source": relative_source.as_posix(),
                    "output_file": str(output_path),
                    "spectrogram_file": "" if spectrogram_path is None else str(spectrogram_path),
                    "session_group": group,
                    "split": split,
                    "event_index": event_index,
                    "selection_origin": origin,
                    "annotation_confidence": confidence,
                    "declared_input_rate_hz": declared_rate,
                    "input_subtype": input_subtype,
                    "stored_duration_seconds": f"{duration_stored:.6f}",
                    "time_expansion_factor": args.time_factor,
                    "effective_source_rate_hz": f"{declared_rate * args.time_factor:.6f}",
                    "output_rate_hz": args.target_rate,
                    "burst_start_stored_seconds": f"{start:.6f}",
                    "burst_end_stored_seconds": f"{end:.6f}",
                    "burst_start_restored_seconds": f"{start / args.time_factor:.6f}",
                    "burst_end_restored_seconds": f"{end / args.time_factor:.6f}",
                    "crop_start_restored_seconds": f"{crop_start:.6f}",
                    "crop_end_restored_seconds": f"{crop_end:.6f}",
                    "crop_duration_seconds": args.crop_duration,
                    "filter_low_hz": args.low_cut,
                    "filter_high_hz": args.high_cut,
                    "filter_order": args.filter_order,
                    "normalization_gain_db": f"{gain_db:.3f}",
                    "candidate_band_snr_db": "" if math.isnan(snr_db) else f"{snr_db:.3f}",
                    "candidate_sweep_hz_per_second": "" if math.isnan(sweep) else f"{sweep:.3f}",
                    "review_status": "reviewed" if origin == "annotation" else "needs_review",
                }
            )
            print(f"  wrote {output_path.relative_to(output_root)}", flush=True)

    candidate_fields = [
        "source_file",
        "relative_source",
        "session_group",
        "split",
        "rank",
        "window_start_stored_seconds",
        "window_end_stored_seconds",
        "burst_start_stored_seconds",
        "burst_end_stored_seconds",
        "band_snr_db",
        "robust_z",
        "sweep_hz_per_second",
        "detection_band_low_hz",
        "detection_band_high_hz",
    ]
    crop_fields = [
        "source_file",
        "relative_source",
        "output_file",
        "spectrogram_file",
        "session_group",
        "split",
        "event_index",
        "selection_origin",
        "annotation_confidence",
        "declared_input_rate_hz",
        "input_subtype",
        "stored_duration_seconds",
        "time_expansion_factor",
        "effective_source_rate_hz",
        "output_rate_hz",
        "burst_start_stored_seconds",
        "burst_end_stored_seconds",
        "burst_start_restored_seconds",
        "burst_end_restored_seconds",
        "crop_start_restored_seconds",
        "crop_end_restored_seconds",
        "crop_duration_seconds",
        "filter_low_hz",
        "filter_high_hz",
        "filter_order",
        "normalization_gain_db",
        "candidate_band_snr_db",
        "candidate_sweep_hz_per_second",
        "review_status",
    ]
    write_csv(output_root / "candidates.csv", candidate_fields, candidate_rows)
    write_csv(output_root / "manifest.csv", crop_fields, crop_rows)
    return len(sources), len(crop_rows)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect Muscardinus bursts, undo recorder time expansion, filter the "
            "restored audio, and write non-destructive training crops."
        )
    )
    parser.add_argument("input", type=Path, help="Input audio file or directory (searched recursively).")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("generated_muscardin_data"),
        help="Generated-data directory (default: generated_muscardin_data).",
    )
    parser.add_argument("--time-factor", type=positive_float, default=10.0, help="Stored time-expansion factor (default: 10).")
    parser.add_argument("--expected-input-rate", type=int, default=25000, help="Fail if a header rate differs; use 0 to disable (default: 25000).")
    parser.add_argument("--target-rate", type=int, default=256000, help="Restored output rate in Hz (default: 256000).")
    parser.add_argument(
        "--detection-band",
        type=float,
        nargs=2,
        metavar=("LOW_HZ", "HIGH_HZ"),
        default=(1200.0, 3000.0),
        help="Burst search band in the stored representation (default: 1200 3000).",
    )
    parser.add_argument("--detection-window", type=positive_float, default=3.0, help="Stored-time scoring window in seconds (default: 3).")
    parser.add_argument("--candidates", type=int, default=3, help="Candidate proposals per source in candidates.csv (default: 3).")
    parser.add_argument("--candidate-separation", type=positive_float, default=6.0, help="Minimum stored-time separation between proposals (default: 6).")
    parser.add_argument("--auto-events", type=int, default=1, help="Automatic proposals cropped per unannotated source (default: 1).")
    parser.add_argument("--crop-duration", type=positive_float, default=1.0, help="Fixed restored crop duration in seconds (default: 1).")
    parser.add_argument("--low-cut", type=non_negative_float, default=10000.0, help="Restored-audio high-pass cutoff in Hz (default: 10000).")
    parser.add_argument("--high-cut", type=non_negative_float, default=120000.0, help="Restored-audio low-pass cutoff in Hz; 0 disables it (default: 120000).")
    parser.add_argument("--filter-order", type=int, default=6, help="Butterworth filter order (default: 6).")
    parser.add_argument("--fade-ms", type=non_negative_float, default=5.0, help="Cosine fade at crop boundaries in milliseconds (default: 5).")
    parser.add_argument("--normalize-dbfs", type=float, default=None, help="Optional peak-normalization target, e.g. -3; disabled by default.")
    parser.add_argument("--spectrograms", action="store_true", help="Render a PNG spectrogram for every generated crop.")
    parser.add_argument(
        "--spectrogram-size",
        type=int,
        nargs=2,
        default=(1200, 700),
        metavar=("WIDTH", "HEIGHT"),
        help="Spectrogram PNG dimensions (default: 1200 700).",
    )
    parser.add_argument(
        "--spectrogram-dynamic-range",
        type=positive_float,
        default=80.0,
        help="Displayed spectrogram range in dB (default: 80).",
    )
    parser.add_argument("--annotations", type=Path, help="Reviewed CSV with filename, burst_start_seconds, burst_end_seconds, confidence.")
    parser.add_argument("--require-annotations", action="store_true", help="Do not create crops for files absent from --annotations.")
    parser.add_argument("--detect-only", action="store_true", help="Write candidate diagnostics but no audio crops.")
    parser.add_argument("--class-name", default=DEFAULT_CLASS_NAME, help=f"Output class folder (default: {DEFAULT_CLASS_NAME}).")
    parser.add_argument("--assign-splits", action="store_true", help="Assign session groups to deterministic train/validation/test manifest splits.")
    parser.add_argument("--split-ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--split-seed", default="muscardin-v1", help="Seed for deterministic group split assignment.")
    parser.add_argument("--limit", type=int, help="Process only the first N discovered files (for checks).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing generated WAV crops.")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.candidates < 1:
        raise ValueError("--candidates must be at least one")
    if args.auto_events < 1 or args.auto_events > args.candidates:
        raise ValueError("--auto-events must be between one and --candidates")
    if args.target_rate <= 0:
        raise ValueError("--target-rate must be positive")
    if args.expected_input_rate < 0:
        raise ValueError("--expected-input-rate cannot be negative")
    if args.filter_order < 1:
        raise ValueError("--filter-order must be at least one")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one")
    if args.normalize_dbfs is not None and args.normalize_dbfs > 0:
        raise ValueError("--normalize-dbfs must be 0 or lower")
    if args.spectrogram_size[0] < 400 or args.spectrogram_size[1] < 300:
        raise ValueError("--spectrogram-size must be at least 400 300")
    if args.require_annotations and args.annotations is None:
        raise ValueError("--require-annotations requires --annotations")
    deterministic_group_split("validation", args.split_ratios, args.split_seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        validate_arguments(args)
        files_processed, crops_written = run_pipeline(args)
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        f"Done: analyzed {files_processed} file(s), wrote {crops_written} crop(s) to {args.output}.",
        flush=True,
    )
    if crops_written and not args.annotations:
        print("Automatic crops are unreviewed; inspect candidates.csv before training.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
