"""Audio loading / decoding helpers.

Decodes uploaded audio (WAV, MP3, browser WebM/Opus, etc.) strictly in memory
via an ffmpeg pipe to a mono float32 waveform at 16 kHz, and assesses signal
quality ('good' | 'degraded' | 'insufficient').
"""
from __future__ import annotations

import subprocess

import numpy as np

TARGET_SR = 16000
DEFAULT_DECODE_TIMEOUT_S = 5.0


class AudioDecodeError(ValueError):
    """Raised when uploaded audio bytes cannot be decoded into a valid waveform."""


class AudioDecodeTimeoutError(AudioDecodeError, TimeoutError):
    """Raised when ffmpeg decoding exceeds the configured timeout."""


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    timeout_s: float = DEFAULT_DECODE_TIMEOUT_S,
) -> tuple[np.ndarray, int]:
    """Decode raw audio bytes in memory to a mono float32 waveform at `target_sr`."""
    if target_sr <= 0:
        raise ValueError(f"target_sr must be positive, got {target_sr}")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")
    if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) == 0:
        raise AudioDecodeError("Audio payload is empty")

    payload = bytes(raw) if not isinstance(raw, bytes) else raw

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeTimeoutError(
            f"ffmpeg decode timed out after {timeout_s:.2f}s"
        ) from exc
    except OSError as exc:
        raise AudioDecodeError(f"Failed to invoke ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        summary = err_msg.splitlines()[-1] if err_msg else f"exit code {proc.returncode}"
        raise AudioDecodeError(f"ffmpeg failed to decode audio: {summary}")

    pcm_bytes = proc.stdout
    if len(pcm_bytes) < 4 or len(pcm_bytes) % 4 != 0:
        raise AudioDecodeError("Decoded audio stream contains no valid PCM samples")

    wave = np.frombuffer(pcm_bytes, dtype="<f4").astype(np.float32, copy=True)
    if wave.size == 0 or not np.all(np.isfinite(wave)):
        raise AudioDecodeError("Decoded waveform is empty or contains non-finite values")

    return wave, target_sr


def _inband_spectral_flatness(frames: np.ndarray, sr: int) -> float:
    """Compute median Wiener entropy across frames in the 300-3400 Hz speech band."""
    n_fft = frames.shape[1]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = (freqs >= 300.0) & (freqs <= min(3400.0, 0.48 * sr))
    if int(np.sum(band)) < 4:
        band = slice(1, None)

    window = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(frames * window, axis=1)[:, band]
    power = np.maximum(np.abs(spec) ** 2, 1e-18)

    geo_mean = np.exp(np.mean(np.log(power), axis=1))
    arith_mean = np.mean(power, axis=1)
    flatness = geo_mean / np.maximum(arith_mean, 1e-18)
    return float(np.median(flatness))


def quality_metrics(wave: np.ndarray, sr: int) -> dict[str, float]:
    """Compute reusable waveform quality measurements for logging and confidence gating."""
    if sr <= 0:
        return {
            "duration_s": 0.0,
            "rms_db": -120.0,
            "peak": 0.0,
            "clipped_ratio": 0.0,
            "noise_floor_db": -120.0,
            "speech_level_db": -120.0,
            "dynamic_range_db": 0.0,
            "active_duration_s": 0.0,
            "spectral_flatness": 1.0,
            "peak_spectral_flatness": 1.0,
        }

    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return {
            "duration_s": 0.0,
            "rms_db": -120.0,
            "peak": 0.0,
            "clipped_ratio": 0.0,
            "noise_floor_db": -120.0,
            "speech_level_db": -120.0,
            "dynamic_range_db": 0.0,
            "active_duration_s": 0.0,
            "spectral_flatness": 1.0,
            "peak_spectral_flatness": 1.0,
        }

    duration_s = arr.size / float(sr)
    # Measure rail clipping before DC removal since saturation occurs at +/-1.0.
    clipped_ratio = float(np.mean(np.abs(arr) >= 0.98))

    centered = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(centered ** 2)))
    peak = float(np.max(np.abs(centered)))
    rms_db = 20.0 * float(np.log10(max(rms, 1e-12)))

    frame_len = max(64, int(0.02 * sr))
    n_frames = centered.size // frame_len
    if n_frames == 0:
        return {
            "duration_s": duration_s,
            "rms_db": rms_db,
            "peak": peak,
            "clipped_ratio": clipped_ratio,
            "noise_floor_db": rms_db,
            "speech_level_db": rms_db,
            "dynamic_range_db": 0.0,
            "active_duration_s": 0.0,
            "spectral_flatness": 1.0,
            "peak_spectral_flatness": 1.0,
        }

    frames = centered[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-12))

    noise_floor_db = float(np.percentile(frame_db, 10))
    speech_level_db = float(np.percentile(frame_db, 90))
    dynamic_range_db = speech_level_db - noise_floor_db

    # Gate active frames against an absolute floor so continuous speech without pauses
    # does not get zeroed out by a high 10th-percentile energy estimate.
    active_mask = frame_db >= -45.0
    active_duration_s = float(np.sum(active_mask) * frame_len) / float(sr)
    target_frames = frames[active_mask] if np.any(active_mask) else frames
    spectral_flatness = _inband_spectral_flatness(target_frames, sr)

    # Top-energy frames isolate speech peaks from noise-filled pauses for rejection gating.
    peak_thresh_db = float(np.percentile(frame_db, 70))
    peak_mask = frame_db >= peak_thresh_db
    peak_frames = frames[peak_mask] if np.any(peak_mask) else target_frames
    peak_spectral_flatness = _inband_spectral_flatness(peak_frames, sr)

    return {
        "duration_s": duration_s,
        "rms_db": rms_db,
        "peak": peak,
        "clipped_ratio": clipped_ratio,
        "noise_floor_db": noise_floor_db,
        "speech_level_db": speech_level_db,
        "dynamic_range_db": dynamic_range_db,
        "active_duration_s": active_duration_s,
        "spectral_flatness": spectral_flatness,
        "peak_spectral_flatness": peak_spectral_flatness,
    }


def assess_quality_from_metrics(metrics: dict[str, float]) -> str:
    """Classify waveform usability ('good' | 'degraded' | 'insufficient') from metrics."""
    peak_sfm = metrics.get("peak_spectral_flatness", metrics["spectral_flatness"])
    if (
        metrics["duration_s"] < 0.5
        or metrics["rms_db"] < -48.0
        or metrics["peak"] < 1e-3
        or metrics["active_duration_s"] < 0.3
        or metrics["clipped_ratio"] >= 0.05
        or peak_sfm >= 0.42
        or (metrics["dynamic_range_db"] < 4.0 and peak_sfm >= 0.25)
    ):
        return "insufficient"

    if (
        metrics["duration_s"] < 1.5
        or metrics["active_duration_s"] < 0.8
        or metrics["rms_db"] < -38.0
        or metrics["clipped_ratio"] >= 0.005
        or metrics["spectral_flatness"] >= 0.25
        or (metrics["dynamic_range_db"] < 16.0 and metrics["spectral_flatness"] >= 0.12)
    ):
        return "degraded"

    return "good"


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Assess waveform usability and return 'good' | 'degraded' | 'insufficient'."""
    return assess_quality_from_metrics(quality_metrics(wave, sr))
