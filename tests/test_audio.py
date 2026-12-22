"""Tests for in-memory audio decoding and quality assessment (no external files)."""
from __future__ import annotations

import io
import subprocess
import wave as stdlib_wave

import numpy as np
import pytest

from app.audio import (
    TARGET_SR,
    AudioDecodeError,
    AudioDecodeTimeoutError,
    assess_quality,
    load_audio,
    quality_metrics,
)


def _synth_speech_like(
    duration_s: float = 2.5,
    sr: int = TARGET_SR,
    f0: float = 140.0,
    amplitude: float = 0.25,
    pause_fraction: float = 0.2,
) -> np.ndarray:
    """Generate a harmonic, syllable-modulated signal resembling voiced speech with pauses."""
    t = np.arange(int(duration_s * sr), dtype=np.float32) / float(sr)
    # Fundamental + harmonics roughly shaped like vocal formants.
    signal = (
        0.55 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        + 0.20 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
        + 0.10 * np.sin(2.0 * np.pi * (5.0 * f0) * t)
    )
    # 3.5 Hz syllabic amplitude envelope.
    syllable_env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.5 * t))
    out = signal * syllable_env

    # Carve brief pauses so the noise-floor estimator observes inter-word gaps.
    if pause_fraction > 0.0 and duration_s >= 0.6:
        pause_len = int(out.size * pause_fraction)
        start = max(0, (out.size - pause_len) // 2)
        out[start : start + pause_len] *= 0.005

    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * amplitude).astype(np.float32)


def _encode_wav_bytes(samples: np.ndarray, sr: int, channels: int = 1) -> bytes:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    if channels == 2:
        pcm16 = np.repeat(pcm16[:, None], 2, axis=1).reshape(-1)
    buf = io.BytesIO()
    with stdlib_wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _encode_via_ffmpeg(samples: np.ndarray, sr: int, fmt: str, codec: str) -> bytes:
    raw_f32 = samples.astype("<f4").tobytes()
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            codec,
            "-f",
            fmt,
            "pipe:1",
        ],
        input=raw_f32,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def test_load_audio_decodes_stereo_44k_wav_to_16k_mono():
    src_sr = 44100
    sig = _synth_speech_like(duration_s=2.0, sr=src_sr, f0=180.0, amplitude=0.4)
    wav_bytes = _encode_wav_bytes(sig, sr=src_sr, channels=2)

    wave, sr = load_audio(wav_bytes)
    assert sr == TARGET_SR
    assert wave.dtype == np.float32
    assert wave.ndim == 1
    assert abs(wave.size - int(2.0 * TARGET_SR)) <= 64
    assert assess_quality(wave, sr) == "good"


def test_load_audio_decodes_mp3():
    sig = _synth_speech_like(duration_s=2.0, sr=TARGET_SR, f0=130.0, amplitude=0.35)
    mp3_bytes = _encode_via_ffmpeg(sig, sr=TARGET_SR, fmt="mp3", codec="libmp3lame")

    wave, sr = load_audio(mp3_bytes)
    assert sr == TARGET_SR
    assert wave.dtype == np.float32
    assert wave.ndim == 1
    # MP3 adds small encoder/decoder padding frames, still close to 2.0s.
    assert 1.9 <= wave.size / sr <= 2.15
    assert assess_quality(wave, sr) == "good"


def test_load_audio_decodes_browser_webm_opus():
    # Browser MediaRecorder typically records 48 kHz Opus inside a WebM container.
    src_sr = 48000
    sig = _synth_speech_like(duration_s=2.0, sr=src_sr, f0=165.0, amplitude=0.35)
    webm_bytes = _encode_via_ffmpeg(sig, sr=src_sr, fmt="webm", codec="libopus")

    wave, sr = load_audio(webm_bytes)
    assert sr == TARGET_SR
    assert wave.dtype == np.float32
    assert wave.ndim == 1
    assert 1.9 <= wave.size / sr <= 2.1
    assert assess_quality(wave, sr) == "good"


def test_load_audio_handles_empty_and_invalid_bytes():
    with pytest.raises(AudioDecodeError, match="empty"):
        load_audio(b"")

    with pytest.raises(AudioDecodeError):
        load_audio(b"this is definitely not valid audio data")

    # Truncated WAV header with zero sample data.
    empty_wav = _encode_wav_bytes(np.zeros(0, dtype=np.float32), sr=16000)
    with pytest.raises(AudioDecodeError):
        load_audio(empty_wav)


def test_load_audio_validates_arguments():
    with pytest.raises(ValueError):
        load_audio(b"123", target_sr=0)
    with pytest.raises(ValueError):
        load_audio(b"123", timeout_s=-1.0)


def test_load_audio_handles_decode_timeout(monkeypatch: pytest.MonkeyPatch):
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=0.01)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(AudioDecodeTimeoutError):
        load_audio(b"RIFF....WAVE", timeout_s=0.01)


def test_assess_quality_flags_short_clips():
    too_short = _synth_speech_like(duration_s=0.25, pause_fraction=0.0)
    assert assess_quality(too_short, TARGET_SR) == "insufficient"

    borderline_short = _synth_speech_like(duration_s=0.9, pause_fraction=0.15)
    assert assess_quality(borderline_short, TARGET_SR) == "degraded"


def test_assess_quality_flags_silence_and_dc_offset():
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    assert assess_quality(silence, TARGET_SR) == "insufficient"

    near_silence = _synth_speech_like(duration_s=2.0, amplitude=1e-4)
    assert assess_quality(near_silence, TARGET_SR) == "insufficient"

    dc_only = np.full(TARGET_SR * 2, 0.5, dtype=np.float32)
    assert assess_quality(dc_only, TARGET_SR) == "insufficient"

    # 2.5s clip that is mostly silence except a 0.2s speech burst -> insufficient.
    mostly_silent = np.zeros(int(2.5 * TARGET_SR), dtype=np.float32)
    burst = _synth_speech_like(duration_s=0.2, amplitude=0.35, pause_fraction=0.0)
    mostly_silent[: burst.size] = burst
    assert assess_quality(mostly_silent, TARGET_SR) == "insufficient"


def test_assess_quality_flags_noise():
    rng = np.random.default_rng(42)

    # Pure stationary white noise should be rejected as insufficient.
    pure_noise = rng.normal(0.0, 0.1, size=TARGET_SR * 2).astype(np.float32)
    assert assess_quality(pure_noise, TARGET_SR) == "insufficient"

    # Speech overwhelmed by -6 dB heavy noise (noise 2x speech RMS) -> insufficient.
    clean = _synth_speech_like(duration_s=2.5, amplitude=0.25)
    clean_rms = float(np.sqrt(np.mean(clean ** 2)))
    overwhelming_noise = rng.normal(0.0, clean_rms * 2.0, size=clean.size).astype(np.float32)
    assert assess_quality(clean + overwhelming_noise, TARGET_SR) == "insufficient"

    # Speech + moderate noise (~10 dB global) with noisy pauses -> degraded (not rejected).
    moderate_noise = rng.normal(0.0, clean_rms * 0.32, size=clean.size).astype(np.float32)
    assert assess_quality(clean + moderate_noise, TARGET_SR) == "degraded"

    # Speech + light noise (~25 dB active SNR) -> still good.
    light_noise = rng.normal(0.0, clean_rms * 0.05, size=clean.size).astype(np.float32)
    assert assess_quality(clean + light_noise, TARGET_SR) == "good"


def test_assess_quality_flags_clipping():
    # Overdrive signal so ~1.5-2% of samples clip -> degraded.
    clean = _synth_speech_like(duration_s=2.5, amplitude=1.0)
    mod_clipped = np.clip(clean * 1.15, -1.0, 1.0).astype(np.float32)
    assert 0.005 <= float(np.mean(np.abs(mod_clipped) >= 0.98)) < 0.05
    assert assess_quality(mod_clipped, TARGET_SR) == "degraded"

    # Hard-clip >= 10% of samples -> insufficient.
    hard_clipped = np.clip(clean * 4.0, -1.0, 1.0).astype(np.float32)
    assert float(np.mean(np.abs(hard_clipped) >= 0.98)) >= 0.05
    assert assess_quality(hard_clipped, TARGET_SR) == "insufficient"


def test_assess_quality_accepts_continuous_speech_without_pauses():
    # Syllable-modulated speech with no pauses (low dynamic range ~9 dB).
    continuous = _synth_speech_like(duration_s=2.5, amplitude=0.25, pause_fraction=0.0)
    m = quality_metrics(continuous, TARGET_SR)
    assert m["dynamic_range_db"] < 12.0
    assert assess_quality(continuous, TARGET_SR) == "good"

    # Unmodulated sustained harmonic vowel (~0 dB dynamic range) must not be rejected.
    t = np.arange(int(2.0 * TARGET_SR), dtype=np.float32) / float(TARGET_SR)
    sustained_vowel = (
        0.18 * np.sin(2.0 * np.pi * 140.0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 280.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 420.0 * t)
    ).astype(np.float32)
    m_vowel = quality_metrics(sustained_vowel, TARGET_SR)
    assert m_vowel["dynamic_range_db"] < 1.0
    assert assess_quality(sustained_vowel, TARGET_SR) == "good"


def test_quality_metrics_returns_expected_measurements():
    clean = _synth_speech_like(duration_s=2.0, amplitude=0.25)
    m = quality_metrics(clean, TARGET_SR)
    expected_keys = {
        "duration_s",
        "rms_db",
        "peak",
        "clipped_ratio",
        "noise_floor_db",
        "speech_level_db",
        "dynamic_range_db",
        "active_duration_s",
        "spectral_flatness",
        "peak_spectral_flatness",
    }
    assert set(m.keys()) == expected_keys
    assert 1.99 <= m["duration_s"] <= 2.01
    assert m["active_duration_s"] > 1.0
    assert m["spectral_flatness"] < 0.1

    invalid = quality_metrics(np.array([], dtype=np.float32), TARGET_SR)
    assert invalid["duration_s"] == 0.0
    assert invalid["spectral_flatness"] == 1.0


def test_assess_quality_handles_invalid_arrays():
    assert assess_quality(np.array([], dtype=np.float32), TARGET_SR) == "insufficient"
    assert assess_quality(np.array([np.nan] * TARGET_SR, dtype=np.float32), TARGET_SR) == "insufficient"
    assert assess_quality(np.zeros((100, 2), dtype=np.float32), TARGET_SR) == "insufficient"
    assert assess_quality(np.zeros(TARGET_SR, dtype=np.float32), 0) == "insufficient"
