"""Caller attribute inference.

Implements:
1. Gender classification via `prithivMLmods/Common-Voice-Gender-Detection`
   (Apache-2.0, fine-tuned from `facebook/wav2vec2-base-960h`, Apache-2.0) with
   quality-aware temperature scaling fit on LibriSpeech dev-clean `cal_fit`
   speakers.
2. Language identification via `openai/whisper-tiny` (Apache-2.0) using a single
   encoder + decoder-start language-token pass only (no transcription).

Both models are pinned to immutable commit SHAs, loaded once, and executed on
CPU. Age bracket remains "unknown".
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
)

from app.audio import TARGET_SR, assess_quality_from_metrics, quality_metrics
from app.models import Attribute

GENDER_MODEL_ID = "prithivMLmods/Common-Voice-Gender-Detection"
GENDER_MODEL_REVISION = "ebbf41293c8dbea45c5bb0de6e3ef77bf89cc2ee"
GENDER_MODEL_LICENSE = "apache-2.0"
GENDER_CONFIDENCE_THRESHOLD = 0.75

LANGUAGE_MODEL_ID = "openai/whisper-tiny"
LANGUAGE_MODEL_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
LANGUAGE_MODEL_LICENSE = "apache-2.0"
# Selected on FLEURS dev speakers (0.913 answered accuracy on dev; 0.865 clean / 0.873 phone on test).
LANGUAGE_CONFIDENCE_THRESHOLD = 0.50

MAX_AUDIO_SECONDS = 4.0
MAX_LANGUAGE_AUDIO_SECONDS = 30.0

# Temperature-scaling parameters fit exclusively on LibriSpeech dev-clean cal_fit speakers.
DEFAULT_CAL_INTERCEPT = 0.6049
DEFAULT_CAL_FLATNESS_SLOPE = 1.1040


def _empty_attributes() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


@dataclass(frozen=True)
class ConfidenceCalibrator:
    """Quality-aware temperature scaling: T(sfm) = exp(a + b * spectral_flatness)."""

    temp_intercept: float = DEFAULT_CAL_INTERCEPT
    temp_flatness_slope: float = DEFAULT_CAL_FLATNESS_SLOPE
    min_log_temp: float = -2.0
    max_log_temp: float = 4.0

    def temperature(self, spectral_flatness: float = 0.0) -> float:
        log_t = self.temp_intercept + self.temp_flatness_slope * float(spectral_flatness)
        clamped = max(self.min_log_temp, min(self.max_log_temp, log_t))
        return float(np.exp(clamped))

    def calibrate_logits(
        self,
        logits: torch.Tensor,
        spectral_flatness: float = 0.0,
    ) -> list[float]:
        temp = self.temperature(spectral_flatness)
        return torch.softmax(logits.float() / temp, dim=-1).tolist()


@dataclass(frozen=True)
class InferenceResult:
    """Prediction outputs, raw model probabilities, calibrated probabilities, and logit margins."""

    attributes: dict[str, Attribute]
    raw_scores: dict[str, dict[str, float]]
    calibrated_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    logit_margins: dict[str, float] = field(default_factory=dict)
    skipped: bool = False


class Predictor:
    """Load pinned gender + language models once on CPU and reuse across requests."""

    def __init__(
        self,
        model: Any = None,
        feature_extractor: Any = None,
        lang_model: Any = None,
        lang_feature_extractor: Any = None,
        confidence_threshold: float = GENDER_CONFIDENCE_THRESHOLD,
        language_confidence_threshold: float = LANGUAGE_CONFIDENCE_THRESHOLD,
        max_audio_seconds: float = MAX_AUDIO_SECONDS,
        sample_rate: int = TARGET_SR,
        calibrator: ConfidenceCalibrator | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got {confidence_threshold}"
            )
        if not 0.0 <= language_confidence_threshold <= 1.0:
            raise ValueError(
                "language_confidence_threshold must be in [0, 1], "
                f"got {language_confidence_threshold}"
            )
        if max_audio_seconds <= 0:
            raise ValueError(f"max_audio_seconds must be positive, got {max_audio_seconds}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        self.model_id = GENDER_MODEL_ID
        self.model_revision = GENDER_MODEL_REVISION
        self.model_license = GENDER_MODEL_LICENSE
        self.lang_model_id = LANGUAGE_MODEL_ID
        self.lang_model_revision = LANGUAGE_MODEL_REVISION
        self.lang_model_license = LANGUAGE_MODEL_LICENSE
        self.confidence_threshold = confidence_threshold
        self.language_confidence_threshold = language_confidence_threshold
        self.max_audio_seconds = max_audio_seconds
        self.sample_rate = sample_rate
        self.calibrator = calibrator if calibrator is not None else ConfidenceCalibrator()

        if model is None and lang_model is None:
            try:
                if torch.get_num_interop_threads() > 1:
                    torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        self.feature_extractor = (
            feature_extractor
            if feature_extractor is not None
            else AutoFeatureExtractor.from_pretrained(
                GENDER_MODEL_ID,
                revision=GENDER_MODEL_REVISION,
            )
        )
        loaded_model = (
            model
            if model is not None
            else AutoModelForAudioClassification.from_pretrained(
                GENDER_MODEL_ID,
                revision=GENDER_MODEL_REVISION,
            )
        )
        if hasattr(loaded_model, "to"):
            loaded_model = loaded_model.to("cpu")
        if hasattr(loaded_model, "eval"):
            loaded_model.eval()
        self.model = loaded_model

        raw_id2label = getattr(getattr(self.model, "config", None), "id2label", None) or {
            0: "female",
            1: "male",
        }
        self.id2label: dict[int, str] = {
            int(idx): str(label).strip().lower() for idx, label in raw_id2label.items()
        }

        self.lang_feature_extractor = (
            lang_feature_extractor
            if lang_feature_extractor is not None
            else WhisperFeatureExtractor.from_pretrained(
                LANGUAGE_MODEL_ID,
                revision=LANGUAGE_MODEL_REVISION,
            )
        )
        loaded_lang_model = (
            lang_model
            if lang_model is not None
            else WhisperForConditionalGeneration.from_pretrained(
                LANGUAGE_MODEL_ID,
                revision=LANGUAGE_MODEL_REVISION,
            )
        )
        if hasattr(loaded_lang_model, "to"):
            loaded_lang_model = loaded_lang_model.to("cpu")
        if hasattr(loaded_lang_model, "eval"):
            loaded_lang_model.eval()
        self.lang_model = loaded_lang_model

        gen_cfg = getattr(self.lang_model, "generation_config", None)
        lang_to_id = getattr(gen_cfg, "lang_to_id", None) or {"<|en|>": 50259}
        self._lang_codes: list[str] = [
            str(tok).strip("<|>").strip().lower() for tok in lang_to_id.keys()
        ]
        self._lang_token_ids = torch.tensor(
            [int(tid) for tid in lang_to_id.values()],
            dtype=torch.long,
        )
        start_id = int(getattr(gen_cfg, "decoder_start_token_id", 50258) or 50258)
        self._lang_decoder_input_ids = torch.tensor([[start_id]], dtype=torch.long)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="infer")

    def close(self) -> None:
        """Release worker threads held by this Predictor."""
        self._executor.shutdown(wait=False)

    @staticmethod
    def _logit_margin(logits: torch.Tensor) -> float:
        vals = sorted((float(v) for v in logits.tolist()), reverse=True)
        if len(vals) >= 2:
            return float(vals[0] - vals[1])
        return float(vals[0]) if vals else 0.0

    def predict_with_scores(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str | None = None,
        metrics: dict[str, float] | None = None,
    ) -> InferenceResult:
        """Run gender + language-ID inference and return attributes, scores, and margins."""
        resolved_metrics = quality_metrics(wave, sr) if metrics is None else metrics
        resolved_quality = (
            assess_quality_from_metrics(resolved_metrics) if quality is None else quality
        )
        if resolved_quality == "insufficient":
            return InferenceResult(
                attributes=_empty_attributes(),
                raw_scores={},
                calibrated_scores={},
                logit_margins={},
                skipped=True,
            )

        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz audio, got {sr} Hz")

        arr = np.asarray(wave, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            return InferenceResult(
                attributes=_empty_attributes(),
                raw_scores={},
                calibrated_scores={},
                logit_margins={},
                skipped=True,
            )

        max_samples = int(round(self.max_audio_seconds * sr))
        clipped = arr[:max_samples]
        lang_wave = arr[: int(round(MAX_LANGUAGE_AUDIO_SECONDS * sr))]
        spectral_flatness = float(resolved_metrics.get("spectral_flatness", 0.0))

        def _run_gender() -> tuple[torch.Tensor, list[float], list[float]]:
            gender_inputs = self.feature_extractor(
                clipped,
                sampling_rate=sr,
                return_tensors="pt",
                padding=True,
            )
            gender_cpu_inputs = {
                key: val.to("cpu") if hasattr(val, "to") else val
                for key, val in gender_inputs.items()
            }
            with torch.inference_mode():
                gender_outputs = self.model(**gender_cpu_inputs)
                gender_logits = gender_outputs.logits[0].float().cpu()
                raw_gender_probs = torch.softmax(gender_logits, dim=-1).tolist()
                cal_gender_probs = self.calibrator.calibrate_logits(
                    gender_logits,
                    spectral_flatness=spectral_flatness,
                )
            return gender_logits, raw_gender_probs, cal_gender_probs

        def _run_language() -> tuple[torch.Tensor, list[float]]:
            lang_inputs = self.lang_feature_extractor(
                lang_wave,
                sampling_rate=sr,
                return_tensors="pt",
            )
            lang_features = lang_inputs["input_features"]
            if hasattr(lang_features, "to"):
                lang_features = lang_features.to("cpu")
            with torch.inference_mode():
                # Language detection only: one encoder + decoder-start pass, no generate()/transcription.
                lang_outputs = self.lang_model(
                    input_features=lang_features,
                    decoder_input_ids=self._lang_decoder_input_ids,
                    use_cache=False,
                )
                lang_vocab_logits = lang_outputs.logits[0, -1].float().cpu()
                lang_logits = lang_vocab_logits[self._lang_token_ids]
                lang_probs = torch.softmax(lang_logits, dim=-1).tolist()
            return lang_logits, lang_probs

        fut_gender = self._executor.submit(_run_gender)
        fut_lang = self._executor.submit(_run_language)
        gender_logits, raw_gender_probs, cal_gender_probs = fut_gender.result()
        lang_logits, lang_probs = fut_lang.result()

        raw_gender = {
            self.id2label.get(idx, str(idx)): float(prob)
            for idx, prob in enumerate(raw_gender_probs)
        }
        cal_gender = {
            self.id2label.get(idx, str(idx)): float(prob)
            for idx, prob in enumerate(cal_gender_probs)
        }
        best_gender, best_gender_prob = max(cal_gender.items(), key=lambda item: item[1])

        raw_lang = {
            code: float(prob) for code, prob in zip(self._lang_codes, lang_probs)
        }
        best_lang, best_lang_prob = max(raw_lang.items(), key=lambda item: item[1])

        attrs = _empty_attributes()
        if best_gender_prob >= self.confidence_threshold and best_gender in {"female", "male"}:
            attrs["gender"] = Attribute(
                prediction=best_gender,
                confidence=round(float(best_gender_prob), 4),
            )
        if best_lang_prob >= self.language_confidence_threshold and best_lang:
            attrs["language"] = Attribute(
                prediction=best_lang,
                confidence=round(float(best_lang_prob), 4),
            )

        return InferenceResult(
            attributes=attrs,
            raw_scores={"gender": raw_gender, "language": raw_lang},
            calibrated_scores={"gender": cal_gender},
            logit_margins={
                "gender": self._logit_margin(gender_logits),
                "language": self._logit_margin(lang_logits),
            },
            skipped=False,
        )

    def warmup(self) -> None:
        """Run a full-window dummy forward pass on CPU so startup warms both models."""
        n_samples = int(round(self.max_audio_seconds * self.sample_rate))
        t = np.arange(n_samples, dtype=np.float32) / float(self.sample_rate)
        dummy_wave = (0.2 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
        self.predict_with_scores(dummy_wave, self.sample_rate, quality="good")

    def predict(
        self,
        wave: np.ndarray,
        sr: int,
        quality: str | None = None,
        metrics: dict[str, float] | None = None,
    ) -> dict[str, Attribute]:
        """Return 'gender', 'age_bracket', and 'language' Attributes."""
        return self.predict_with_scores(
            wave,
            sr,
            quality=quality,
            metrics=metrics,
        ).attributes
