"""Contract tests for /healthz and POST /analyze using generated audio and an offline predictor."""
from __future__ import annotations

import io
from types import SimpleNamespace
import wave as stdlib_wave

from fastapi.testclient import TestClient
import numpy as np
import torch

from app.audio import TARGET_SR
from app.inference import Predictor
from app.main import create_app


class _OfflineFeatureExtractor:
    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt", padding: bool = True):
        arr = np.asarray(wave, dtype=np.float32)
        return {"input_values": torch.from_numpy(arr).unsqueeze(0)}


class _OfflineGenderModel:
    def __init__(self) -> None:
        self._logits = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        self.config = SimpleNamespace(id2label={0: "female", 1: "male"})

    def to(self, device: str):
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        return SimpleNamespace(logits=self._logits)


class _OfflineLangFeatureExtractor:
    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt"):
        return {"input_features": torch.zeros((1, 80, 3000), dtype=torch.float32)}


class _OfflineLangModel:
    def __init__(self) -> None:
        self.generation_config = SimpleNamespace(
            decoder_start_token_id=50258,
            lang_to_id={"<|en|>": 50259, "<|es|>": 50262},
        )
        logits = torch.full((1, 1, 50300), -50.0, dtype=torch.float32)
        logits[0, 0, 50259] = 4.0
        logits[0, 0, 50262] = 0.0
        self._logits = logits

    def to(self, device: str):
        return self

    def eval(self):
        return self

    def __call__(self, input_features=None, decoder_input_ids=None, use_cache=False):
        return SimpleNamespace(logits=self._logits)


def _offline_app():
    predictor = Predictor(
        model=_OfflineGenderModel(),
        feature_extractor=_OfflineFeatureExtractor(),
        lang_model=_OfflineLangModel(),
        lang_feature_extractor=_OfflineLangFeatureExtractor(),
    )
    return create_app(predictor=predictor)


def _generated_wav_bytes(duration_s: float = 2.0, sr: int = TARGET_SR) -> bytes:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 175.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 350.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 525.0 * t)
    )
    env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.5 * t))
    wave = sig * env
    wave[int(0.4 * n) : int(0.55 * n)] *= 0.005
    wave = (wave / np.max(np.abs(wave)) * 0.3).astype(np.float32)

    pcm16 = (np.clip(wave, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with stdlib_wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_healthz():
    with TestClient(_offline_app()) as client:
        assert client.get("/healthz").json()["ok"] is True


def test_analyze_returns_contract():
    wav_bytes = _generated_wav_bytes()
    with TestClient(_offline_app()) as client:
        res = client.post("/analyze", files={"audio": ("generated.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert set(["contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"]) <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert body["gender"]["prediction"] in {"male", "female", "unknown"}
    assert 0.0 <= body["gender"]["confidence"] <= 1.0
    assert body["language"]["prediction"] in {"en", "es", "unknown"}
    assert 0.0 <= body["language"]["confidence"] <= 1.0
