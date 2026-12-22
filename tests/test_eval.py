"""Offline unit tests for gender evaluation metrics, sampling, and speaker-disjoint splits."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.eval_gender import (
    EvalRecord,
    apply_policy,
    compute_brier,
    compute_ece,
    fit_temperature_calibrator,
    parse_speakers_txt,
    select_balanced_samples,
    summarize_records,
)
from scripts.eval_language import (
    PROVISIONAL_LANGUAGE_THRESHOLD,
    LangEvalRecord,
    compare_thresholds,
    compute_multiclass_brier,
    select_language_threshold,
    summarize_language_records,
)


def test_compute_ece_and_brier_perfect_vs_miscalibrated():
    # Perfectly calibrated: confidence 0.8 on 4/5 correct -> ECE = 0.0
    assert compute_ece([0.8] * 5, [True, True, True, True, False]) == pytest.approx(0.0)
    # Overconfident: confidence 0.9 on 2/4 correct (0.5 acc) -> ECE = 0.4
    assert compute_ece([0.9] * 4, [True, True, False, False]) == pytest.approx(0.4)

    # Brier: exact predictions vs 50/50 guessing
    assert compute_brier([1.0, 0.0], [1, 0]) == pytest.approx(0.0)
    assert compute_brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert compute_brier([0.8, 0.2], [1, 0]) == pytest.approx(0.04)


def test_summarize_records_reports_all_requested_metrics():
    records = [
        # Female: 1 correct answered, 1 low-confidence unknown (not skipped)
        EvalRecord("s1", "eval", "female", "female", 0.90, "good", False, {"female": 0.90, "male": 0.10}, 2.2, 10.0),
        EvalRecord("s2", "eval", "female", "unknown", 0.0, "degraded", False, {"female": 0.60, "male": 0.40}, 0.4, 10.0),
        # Male: 1 correct answered, 1 skipped insufficient (excluded from ECE/Brier)
        EvalRecord("s3", "eval", "male", "male", 0.85, "good", False, {"female": 0.15, "male": 0.85}, 1.7, 10.0),
        EvalRecord("s4", "eval", "male", "unknown", 0.0, "insufficient", True, {}, None, 1.0),
    ]
    summary = summarize_records(records)
    assert summary["total"] == 4
    assert summary["answered"] == 2
    assert summary["scored"] == 3
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["unknown_rate"] == pytest.approx(0.5)
    assert summary["insufficient_rate"] == pytest.approx(0.25)
    assert summary["accuracy_when_answered"] == pytest.approx(1.0)
    assert summary["per_class_recall"]["female"] == pytest.approx(0.5)
    assert summary["per_class_recall"]["male"] == pytest.approx(0.5)
    assert summary["quality_counts"] == {"good": 2, "degraded": 1, "insufficient": 1}
    # All 3 scored clips had top-class predicted label == true label, confs=[0.90, 0.60, 0.85]
    # ECE = (1/3)*|1 - 0.90| + (1/3)*|1 - 0.60| + (1/3)*|1 - 0.85| = 0.65 / 3
    assert summary["ece"] == pytest.approx(0.65 / 3.0, abs=1e-6)
    # Brier over scored: ((0.1-0)^2 + (0.4-0)^2 + (0.85-1)^2) / 3 = (0.01 + 0.16 + 0.0225)/3
    assert summary["brier"] == pytest.approx(0.1925 / 3.0, abs=1e-6)


def test_parse_speakers_txt_and_balanced_speaker_disjoint_selection():
    speakers_txt = "\n".join(
        [
            "; ID | SEX | SUBSET | MINUTES | NAME",
            "101 | F | dev-clean | 8.0 | Alice",
            "102 | F | dev-clean | 8.0 | Beth",
            "103 | F | dev-clean | 8.0 | Cara",
            "201 | M | dev-clean | 8.0 | Dan",
            "202 | M | dev-clean | 8.0 | Eli",
            "999 | M | train-clean-100 | 10.0 | IgnoreMe",
        ]
    )
    genders = parse_speakers_txt(speakers_txt, subset="dev-clean")
    assert genders == {
        "101": "female",
        "102": "female",
        "103": "female",
        "201": "male",
        "202": "male",
    }

    files_by_spk = {
        spk: [Path(f"{spk}_{i}.flac") for i in range(6)]
        for spk in genders
    }
    samples = select_balanced_samples(
        files_by_spk,
        genders,
        max_per_speaker=3,
        cal_fraction=0.5,
        seed=42,
    )
    # Min speakers per gender is 2 (201, 202), capped at 3 clips each -> 6 female + 6 male = 12
    assert len(samples) == 12
    assert sum(1 for s in samples if s.gender == "female") == 6
    assert sum(1 for s in samples if s.gender == "male") == 6

    cal_spks = {s.speaker_id for s in samples if s.split == "cal_fit"}
    eval_spks = {s.speaker_id for s in samples if s.split == "eval"}
    assert cal_spks and eval_spks
    assert cal_spks.isdisjoint(eval_spks)


def test_download_resumable_uses_range_header_on_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import io
    import urllib.request
    from scripts.eval_gender import download_resumable

    dest = tmp_path / "archive.tar.gz"
    part = tmp_path / "archive.tar.gz.part"
    part.write_bytes(b"hello ")

    seen_ranges: list[str | None] = []

    class _FakeResp(io.BytesIO):
        status = 206
        headers = {"Content-Length": "5"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=30):
        seen_ranges.append(req.headers.get("Range"))
        return _FakeResp(b"world")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = download_resumable("https://example.com/archive.tar.gz", dest, chunk_size=4)
    assert out == dest
    assert seen_ranges == ["bytes=6-"]
    assert dest.read_bytes() == b"hello world"
    assert not part.exists()


def test_summarize_records_distinguishes_raw_and_calibrated_scores():
    rec = EvalRecord(
        speaker_id="s1",
        split="eval",
        true_gender="male",
        predicted_gender="male",
        confidence=0.80,
        audio_quality="degraded",
        skipped=False,
        raw_scores={"female": 0.05, "male": 0.95},
        calibrated_scores={"female": 0.20, "male": 0.80},
        logit_margin=2.94,
        latency_ms=10.0,
    )
    s_raw = summarize_records([rec], score_source="raw")
    s_cal = summarize_records([rec], score_source="calibrated")
    assert s_raw["ece"] == pytest.approx(0.05, abs=1e-6)
    assert s_cal["ece"] == pytest.approx(0.20, abs=1e-6)
    assert s_raw["brier"] == pytest.approx(0.0025, abs=1e-6)
    assert s_cal["brier"] == pytest.approx(0.04, abs=1e-6)


def test_fit_temperature_calibrator_and_apply_policy():
    clean_metrics = {
        "duration_s": 2.0,
        "rms_db": -20.0,
        "peak": 0.3,
        "clipped_ratio": 0.0,
        "dynamic_range_db": 25.0,
        "active_duration_s": 1.6,
        "spectral_flatness": 0.04,
        "peak_spectral_flatness": 0.02,
    }
    noisy_metrics = {
        **clean_metrics,
        "dynamic_range_db": 12.0,
        "spectral_flatness": 0.48,
        "peak_spectral_flatness": 0.14,
    }
    cal_records = [
        EvalRecord("c1", "cal_fit", "female", "female", 0.99, "good", False, {"female": 0.99, "male": 0.01}, 4.6, 5.0, quality_metrics=clean_metrics),
        EvalRecord("c1", "cal_fit", "male", "male", 0.99, "good", False, {"female": 0.01, "male": 0.99}, 4.6, 5.0, quality_metrics=clean_metrics),
        EvalRecord("c2", "cal_fit", "female", "male", 0.92, "degraded", False, {"female": 0.08, "male": 0.92}, 2.4, 5.0, quality_metrics=noisy_metrics),
        EvalRecord("c2", "cal_fit", "male", "male", 0.95, "degraded", False, {"female": 0.05, "male": 0.95}, 2.9, 5.0, quality_metrics=noisy_metrics),
    ]
    calibrator = fit_temperature_calibrator(cal_records)
    assert calibrator.temperature(0.48) > calibrator.temperature(0.04)

    # Legacy gate rejects noisy_metrics (sfm=0.48 >= 0.42); new gate keeps it degraded.
    legacy_out = apply_policy([cal_records[2]], calibrator=None, use_legacy_gate=True)
    new_out = apply_policy([cal_records[2]], calibrator=calibrator, use_legacy_gate=False)
    assert legacy_out[0].audio_quality == "insufficient"
    assert legacy_out[0].skipped is True
    assert new_out[0].audio_quality == "degraded"
    assert new_out[0].skipped is False


def test_multiclass_brier_and_language_summary_and_threshold_selection():
    probs = [
        {"en": 0.9, "hi": 0.1},
        {"en": 0.2, "hi": 0.8},
    ]
    # (0.01 + 0.01) = 0.02 and (0.04 + 0.04) = 0.08 -> mean = 0.05
    assert compute_multiclass_brier(probs, ["en", "hi"]) == pytest.approx(0.05, abs=1e-6)

    records = [
        LangEvalRecord("en", "dev", "en", 0.90, "good", False, {"en": 0.90, "hi": 0.10}),
        LangEvalRecord("hi", "dev", "hi", 0.65, "degraded", False, {"en": 0.35, "hi": 0.65}),
        LangEvalRecord("ta", "dev", "unknown", 0.0, "degraded", False, {"ta": 0.55, "hi": 0.45}),
        LangEvalRecord("ta", "dev", "unknown", 0.0, "insufficient", True, {}),
    ]
    summary = summarize_language_records(records)
    assert summary["total"] == 4
    assert summary["coverage"] == pytest.approx(0.5)
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["accuracy_when_answered"] == pytest.approx(1.0)
    assert summary["per_language"]["en"]["accuracy"] == pytest.approx(1.0)
    assert summary["per_language"]["ta"]["coverage"] == pytest.approx(0.0)

    chosen, sweep = select_language_threshold(records, candidates=[0.50, 0.70, 0.85], min_answered_accuracy=0.90)
    assert chosen == pytest.approx(0.50)
    assert len(sweep) == 3


def test_compare_thresholds_independent_of_app_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.inference.LANGUAGE_CONFIDENCE_THRESHOLD", 0.50)
    # Record has 0.65 raw confidence (already scored at default 0.50).
    # compare_thresholds must still explicitly evaluate 0.70 vs 0.50.
    records = [
        LangEvalRecord("en", "test", "en", 0.90, "good", False, {"en": 0.90, "hi": 0.10}),
        LangEvalRecord("hi", "test", "hi", 0.65, "good", False, {"en": 0.35, "hi": 0.65}),
    ]
    assert PROVISIONAL_LANGUAGE_THRESHOLD == pytest.approx(0.70)
    compared = compare_thresholds(records, selected_threshold=0.50)
    assert compared["provisional"]["coverage"] == pytest.approx(0.5)
    assert compared["selected"]["coverage"] == pytest.approx(1.0)
    assert compared["provisional"]["accuracy"] == pytest.approx(0.5)
    assert compared["selected"]["accuracy"] == pytest.approx(1.0)
