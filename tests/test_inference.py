"""Focused unit tests for Predictor gender and language inference logic (no network required)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.audio import TARGET_SR
from app.inference import (
    GENDER_CONFIDENCE_THRESHOLD,
    GENDER_MODEL_ID,
    GENDER_MODEL_LICENSE,
    GENDER_MODEL_REVISION,
    LANGUAGE_CONFIDENCE_THRESHOLD,
    LANGUAGE_MODEL_ID,
    LANGUAGE_MODEL_LICENSE,
    LANGUAGE_MODEL_REVISION,
    MAX_AUDIO_SECONDS,
    Predictor,
)


class _FakeFeatureExtractor:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt", padding: bool = True):
        arr = np.asarray(wave, dtype=np.float32)
        self.calls.append((arr.size, sampling_rate))
        return {"input_values": torch.from_numpy(arr).unsqueeze(0)}


class _FakeModel:
    def __init__(self, logits: list[float]) -> None:
        self._logits = torch.tensor([logits], dtype=torch.float32)
        self.config = SimpleNamespace(id2label={0: "female", 1: "male"})
        self.device_target: str | None = None
        self.eval_called: bool = False
        self.forward_calls: int = 0

    def to(self, device: str):
        self.device_target = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, **inputs):
        self.forward_calls += 1
        return SimpleNamespace(logits=self._logits)


class _FakeLangFeatureExtractor:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt"):
        arr = np.asarray(wave, dtype=np.float32)
        self.calls.append((arr.size, sampling_rate))
        return {"input_features": torch.zeros((1, 80, 3000), dtype=torch.float32)}


class _FakeLangModel:
    def __init__(self, lang_logits: dict[str, float] | None = None) -> None:
        self.generation_config = SimpleNamespace(
            decoder_start_token_id=50258,
            lang_to_id={"<|en|>": 50259, "<|es|>": 50262, "<|hi|>": 50276},
        )
        vocab_logits = torch.full((1, 1, 50300), -50.0, dtype=torch.float32)
        scores = lang_logits or {"<|en|>": 4.0, "<|es|>": 0.0, "<|hi|>": 0.0}
        for tok, tid in self.generation_config.lang_to_id.items():
            vocab_logits[0, 0, tid] = scores.get(tok, 0.0)
        self._logits = vocab_logits
        self.device_target: str | None = None
        self.eval_called: bool = False
        self.forward_calls: int = 0
        self.seen_decoder_ids: list[list[list[int]]] = []

    def to(self, device: str):
        self.device_target = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, *args, **kwargs):
        raise AssertionError("Language ID must not call generate() / transcribe")

    def __call__(self, input_features=None, decoder_input_ids=None, use_cache=False):
        self.forward_calls += 1
        assert use_cache is False
        self.seen_decoder_ids.append(decoder_input_ids.tolist())
        return SimpleNamespace(logits=self._logits)


def _make_predictor(
    gender_logits: list[float] | None = None,
    lang_logits: dict[str, float] | None = None,
) -> tuple[Predictor, _FakeFeatureExtractor, _FakeModel, _FakeLangFeatureExtractor, _FakeLangModel]:
    fe = _FakeFeatureExtractor()
    model = _FakeModel(gender_logits or [0.0, 4.0])
    lfe = _FakeLangFeatureExtractor()
    lm = _FakeLangModel(lang_logits)
    pred = Predictor(
        model=model,
        feature_extractor=fe,
        lang_model=lm,
        lang_feature_extractor=lfe,
    )
    return pred, fe, model, lfe, lm


def _spoken_wave(duration_s: float = 2.0, sr: int = TARGET_SR) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / float(sr)
    sig = (
        0.55 * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 450.0 * t)
    )
    env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.5 * t))
    out = sig * env
    out[int(0.4 * out.size) : int(0.55 * out.size)] *= 0.005
    return (out / np.max(np.abs(out)) * 0.3).astype(np.float32)


def test_model_metadata_is_pinned_and_apache_licensed():
    assert GENDER_MODEL_ID == "prithivMLmods/Common-Voice-Gender-Detection"
    assert len(GENDER_MODEL_REVISION) == 40
    assert GENDER_MODEL_LICENSE == "apache-2.0"
    assert GENDER_CONFIDENCE_THRESHOLD == 0.75

    assert LANGUAGE_MODEL_ID == "openai/whisper-tiny"
    assert len(LANGUAGE_MODEL_REVISION) == 40
    assert LANGUAGE_MODEL_LICENSE == "apache-2.0"
    assert LANGUAGE_CONFIDENCE_THRESHOLD == 0.50
    assert MAX_AUDIO_SECONDS == 4.0


def test_predictor_places_both_models_on_cpu_in_eval_mode():
    pred, _, model, _, lm = _make_predictor()
    assert pred.model.device_target == "cpu"
    assert pred.model.eval_called is True
    assert pred.lang_model.device_target == "cpu"
    assert pred.lang_model.eval_called is True
    assert model is pred.model and lm is pred.lang_model


def test_predictor_returns_gender_and_language_and_leaves_age_unknown():
    pred, _, _, _, lm = _make_predictor(
        gender_logits=[0.0, 4.0],
        lang_logits={"<|en|>": 0.0, "<|es|>": 4.0, "<|hi|>": 0.0},
    )

    res = pred.predict_with_scores(_spoken_wave(2.0), TARGET_SR)
    assert res.skipped is False
    assert res.attributes["gender"].prediction == "male"
    assert res.attributes["gender"].confidence > 0.75
    assert res.attributes["language"].prediction == "es"
    assert res.attributes["language"].confidence > 0.70
    assert res.attributes["age_bracket"].prediction == "unknown"
    assert res.attributes["age_bracket"].confidence == 0.0
    assert lm.seen_decoder_ids == [[[50258]]]
    assert res.raw_scores["gender"]["male"] == pytest.approx(0.9820, abs=1e-3)
    assert res.calibrated_scores["gender"]["male"] == pytest.approx(
        res.attributes["gender"].confidence, abs=1e-4
    )
    assert res.raw_scores["language"]["es"] == pytest.approx(
        res.attributes["language"].confidence, abs=1e-4
    )
    assert res.logit_margins["gender"] == pytest.approx(4.0, abs=1e-5)
    assert res.logit_margins["language"] == pytest.approx(4.0, abs=1e-5)


def test_predictor_returns_unknown_below_thresholds_while_keeping_raw_scores():
    pred, _, _, _, _ = _make_predictor(
        gender_logits=[0.5, 0.0],
        lang_logits={"<|en|>": 0.2, "<|es|>": 0.1, "<|hi|>": 0.0},
    )

    res = pred.predict_with_scores(_spoken_wave(2.0), TARGET_SR)
    assert res.skipped is False
    assert res.attributes["gender"].prediction == "unknown"
    assert res.attributes["gender"].confidence == 0.0
    assert res.attributes["language"].prediction == "unknown"
    assert res.attributes["language"].confidence == 0.0
    assert res.raw_scores["gender"]["female"] == pytest.approx(0.6225, abs=1e-3)
    assert res.raw_scores["language"]["en"] < 0.50
    assert res.logit_margins["language"] == pytest.approx(0.1, abs=1e-5)


def test_calibrator_downweights_gender_only_under_high_spectral_flatness():
    pred, _, _, _, _ = _make_predictor(
        gender_logits=[0.0, 2.5],
        lang_logits={"<|en|>": 3.0, "<|es|>": 0.0, "<|hi|>": 0.0},
    )

    clean_res = pred.predict_with_scores(
        _spoken_wave(2.0),
        TARGET_SR,
        quality="good",
        metrics={"spectral_flatness": 0.02},
    )
    noisy_res = pred.predict_with_scores(
        _spoken_wave(2.0),
        TARGET_SR,
        quality="degraded",
        metrics={"spectral_flatness": 0.45},
    )
    assert clean_res.attributes["gender"].prediction == "male"
    assert noisy_res.attributes["gender"].prediction == "unknown"
    assert noisy_res.calibrated_scores["gender"]["male"] < 0.75
    assert noisy_res.attributes["language"].prediction == "en"


def test_predictor_warmup_runs_both_models():
    pred, fe, model, lfe, lm = _make_predictor([4.0, 0.0])

    pred.warmup()
    expected_samples = int(4.0 * TARGET_SR)
    assert model.forward_calls == 1
    assert lm.forward_calls == 1
    assert fe.calls == [(expected_samples, TARGET_SR)]
    assert lfe.calls == [(expected_samples, TARGET_SR)]


def test_predictor_skips_insufficient_audio_without_running_either_model():
    pred, fe, model, lfe, lm = _make_predictor([0.0, 4.0])

    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    res = pred.predict_with_scores(silence, TARGET_SR)
    assert res.skipped is True
    assert res.raw_scores == {}
    assert res.attributes["gender"].prediction == "unknown"
    assert res.attributes["language"].prediction == "unknown"
    assert model.forward_calls == 0
    assert lm.forward_calls == 0
    assert fe.calls == []
    assert lfe.calls == []

    res2 = pred.predict_with_scores(_spoken_wave(2.0), TARGET_SR, quality="insufficient")
    assert res2.skipped is True
    assert model.forward_calls == 0
    assert lm.forward_calls == 0


def test_predictor_truncates_gender_to_four_seconds():
    pred, fe, _, lfe, _ = _make_predictor([4.0, 0.0])

    long_wave = _spoken_wave(duration_s=6.5)
    attrs = pred.predict(long_wave, TARGET_SR)

    assert attrs["gender"].prediction == "female"
    assert attrs["language"].prediction == "en"
    assert fe.calls == [(int(4.0 * TARGET_SR), TARGET_SR)]
    assert lfe.calls == [(int(6.5 * TARGET_SR), TARGET_SR)]


def test_predictor_rejects_unexpected_sample_rate():
    pred, _, _, _, _ = _make_predictor([4.0, 0.0])
    with pytest.raises(ValueError, match="16000 Hz"):
        pred.predict(_spoken_wave(2.0, sr=8000), sr=8000, quality="good")
