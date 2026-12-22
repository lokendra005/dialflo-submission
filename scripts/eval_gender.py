"""Gender inference evaluation harness on LibriSpeech dev-clean (CC-BY-4.0).

Downloads LibriSpeech dev-clean resumably into `eval_data/` (gitignored),
balances male/female labels while capping clips per speaker, strictly separates
`cal_fit` and `eval` speakers, fits quality-aware temperature calibration on
`cal_fit` only, and compares raw-model vs calibrated confidence across clean,
noisy, and 8 kHz phone audio on held-out `eval` speakers.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import subprocess
import tarfile
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from app.audio import (
    assess_quality_from_metrics,
    load_audio,
    quality_metrics,
)
from app.inference import (
    GENDER_CONFIDENCE_THRESHOLD,
    ConfidenceCalibrator,
    Predictor,
)

LIBRISPEECH_DEV_CLEAN_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
DEFAULT_DATA_DIR = Path("eval_data")


@dataclass(frozen=True)
class SampleItem:
    path: Path
    speaker_id: str
    gender: str  # "female" | "male"
    split: str = "eval"  # "cal_fit" | "eval"


@dataclass(frozen=True)
class EvalRecord:
    speaker_id: str
    split: str
    true_gender: str
    predicted_gender: str
    confidence: float
    audio_quality: str
    skipped: bool
    raw_scores: dict[str, float]
    logit_margin: float | None
    latency_ms: float
    calibrated_scores: dict[str, float] = field(default_factory=dict)
    quality_metrics: dict[str, float] = field(default_factory=dict)


def compute_ece(
    confidences: list[float],
    correctness: list[bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over [0, 1] probability bins."""
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have identical length")
    n = len(confidences)
    if n == 0:
        return 0.0
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")

    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    ece = 0.0
    for b in range(n_bins):
        low = b / float(n_bins)
        high = (b + 1) / float(n_bins)
        if b == 0:
            mask = (confs >= low) & (confs <= high)
        else:
            mask = (confs > low) & (confs <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(corr[mask]))
        bin_conf = float(np.mean(confs[mask]))
        ece += (count / float(n)) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_brier(probs_positive: list[float], targets_positive: list[int]) -> float:
    """Compute binary Brier score mean((p - y)^2)."""
    if len(probs_positive) != len(targets_positive):
        raise ValueError("probs_positive and targets_positive must have identical length")
    n = len(probs_positive)
    if n == 0:
        return 0.0
    p = np.asarray(probs_positive, dtype=np.float64)
    y = np.asarray(targets_positive, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def summarize_records(
    records: list[EvalRecord],
    n_bins: int = 10,
    score_source: str = "calibrated",
) -> dict[str, Any]:
    """Compute accuracy, coverage, unknown rate, per-class recall, answered accuracy, ECE, and Brier.

    `score_source` selects whether ECE and Brier are computed from
    `'calibrated'` scores (`calibrated_scores`, falling back to `raw_scores` if
    empty) or `'raw'` uncalibrated model probabilities (`raw_scores`).
    """
    if score_source not in {"raw", "calibrated"}:
        raise ValueError(f"Unsupported score_source: {score_source}")

    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "answered": 0,
            "scored": 0,
            "coverage": 0.0,
            "accuracy": 0.0,
            "unknown_rate": 0.0,
            "insufficient_rate": 0.0,
            "accuracy_when_answered": 0.0,
            "per_class_recall": {"female": 0.0, "male": 0.0},
            "quality_counts": {"good": 0, "degraded": 0, "insufficient": 0},
            "ece": 0.0,
            "brier": 0.0,
        }

    correct_all = sum(1 for r in records if r.predicted_gender == r.true_gender)
    answered = [r for r in records if r.predicted_gender != "unknown"]
    correct_answered = sum(1 for r in answered if r.predicted_gender == r.true_gender)
    insufficient_count = sum(1 for r in records if r.audio_quality == "insufficient")

    per_class_recall: dict[str, float] = {}
    for cls in ("female", "male"):
        cls_records = [r for r in records if r.true_gender == cls]
        if cls_records:
            per_class_recall[cls] = sum(
                1 for r in cls_records if r.predicted_gender == cls
            ) / float(len(cls_records))
        else:
            per_class_recall[cls] = 0.0

    quality_counts = {"good": 0, "degraded": 0, "insufficient": 0}
    for r in records:
        if r.audio_quality in quality_counts:
            quality_counts[r.audio_quality] += 1

    scored = [r for r in records if not r.skipped and r.raw_scores]
    confs: list[float] = []
    corrs: list[bool] = []
    probs_male: list[float] = []
    targets_male: list[int] = []
    for r in scored:
        scores = (
            r.calibrated_scores
            if (score_source == "calibrated" and r.calibrated_scores)
            else r.raw_scores
        )
        best_cls, best_prob = max(scores.items(), key=lambda kv: kv[1])
        confs.append(float(best_prob))
        corrs.append(best_cls == r.true_gender)
        probs_male.append(float(scores.get("male", 0.0)))
        targets_male.append(1 if r.true_gender == "male" else 0)

    coverage = len(answered) / float(total)
    return {
        "total": total,
        "answered": len(answered),
        "scored": len(scored),
        "coverage": coverage,
        "accuracy": correct_all / float(total),
        "unknown_rate": 1.0 - coverage,
        "insufficient_rate": insufficient_count / float(total),
        "accuracy_when_answered": (
            correct_answered / float(len(answered)) if answered else 0.0
        ),
        "per_class_recall": per_class_recall,
        "quality_counts": quality_counts,
        "ece": compute_ece(confs, corrs, n_bins=n_bins),
        "brier": compute_brier(probs_male, targets_male),
    }


def legacy_assess_quality(metrics: dict[str, float]) -> str:
    """Baseline quality gate before peak_spectral_flatness separation."""
    if (
        metrics["duration_s"] < 0.5
        or metrics["rms_db"] < -48.0
        or metrics["peak"] < 1e-3
        or metrics["active_duration_s"] < 0.3
        or metrics["clipped_ratio"] >= 0.05
        or metrics["spectral_flatness"] >= 0.42
        or (metrics["dynamic_range_db"] < 4.0 and metrics["spectral_flatness"] >= 0.25)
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


def fit_temperature_calibrator(
    records: list[EvalRecord],
    l2_reg: float = 1e-3,
    steps: int = 800,
    lr: float = 0.25,
) -> ConfidenceCalibrator:
    """Fit T(sfm) = exp(a + b * spectral_flatness) on cal_fit records using pure NumPy."""
    scored = [r for r in records if r.raw_scores and r.logit_margin is not None]
    if not scored:
        return ConfidenceCalibrator()

    margins = np.array([float(r.logit_margin) for r in scored], dtype=np.float64)
    sfms = np.array(
        [float(r.quality_metrics.get("spectral_flatness", 0.0)) for r in scored],
        dtype=np.float64,
    )
    correct = np.array(
        [
            1.0
            if max(r.raw_scores.items(), key=lambda kv: kv[1])[0] == r.true_gender
            else 0.0
            for r in scored
        ],
        dtype=np.float64,
    )

    a, b = 0.0, 0.0
    m_a, m_b = 0.0, 0.0
    v_a, v_b = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        log_t = np.clip(a + b * sfms, -2.0, 4.0)
        temp = np.exp(log_t)
        z = np.clip(margins / temp, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # d(NLL)/dz = p - y; dz/d(log_t) = -z
        d_log_t = (p - correct) * (-z)
        grad_a = float(np.mean(d_log_t)) + 2.0 * l2_reg * a
        grad_b = float(np.mean(d_log_t * sfms)) + 2.0 * l2_reg * b

        m_a = beta1 * m_a + (1.0 - beta1) * grad_a
        m_b = beta1 * m_b + (1.0 - beta1) * grad_b
        v_a = beta2 * v_a + (1.0 - beta2) * (grad_a * grad_a)
        v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

        m_a_hat = m_a / (1.0 - beta1 ** t)
        m_b_hat = m_b / (1.0 - beta1 ** t)
        v_a_hat = v_a / (1.0 - beta2 ** t)
        v_b_hat = v_b / (1.0 - beta2 ** t)

        a -= lr * m_a_hat / (np.sqrt(v_a_hat) + eps)
        b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

    return ConfidenceCalibrator(temp_intercept=float(a), temp_flatness_slope=float(b))


def apply_policy(
    raw_records: list[EvalRecord],
    calibrator: ConfidenceCalibrator | None = None,
    use_legacy_gate: bool = False,
    threshold: float = GENDER_CONFIDENCE_THRESHOLD,
) -> list[EvalRecord]:
    """Re-evaluate saved unskipped records under a chosen quality gate and calibration mode."""
    out: list[EvalRecord] = []
    for r in raw_records:
        quality = (
            legacy_assess_quality(r.quality_metrics)
            if use_legacy_gate
            else assess_quality_from_metrics(r.quality_metrics)
        )
        if quality == "insufficient" or not r.raw_scores:
            out.append(
                EvalRecord(
                    speaker_id=r.speaker_id,
                    split=r.split,
                    true_gender=r.true_gender,
                    predicted_gender="unknown",
                    confidence=0.0,
                    audio_quality=quality,
                    skipped=True,
                    raw_scores={},
                    calibrated_scores={},
                    logit_margin=None,
                    latency_ms=r.latency_ms,
                    quality_metrics=r.quality_metrics,
                )
            )
            continue

        raw_best_lbl, raw_best_p = max(r.raw_scores.items(), key=lambda kv: kv[1])
        other_lbl = "female" if raw_best_lbl == "male" else "male"
        if calibrator is None:
            scores = dict(r.raw_scores)
            conf = float(raw_best_p)
        else:
            sfm = float(r.quality_metrics.get("spectral_flatness", 0.0))
            temp = calibrator.temperature(sfm)
            margin = float(r.logit_margin or 0.0)
            cal_p = float(1.0 / (1.0 + np.exp(-np.clip(margin / temp, -20.0, 20.0))))
            scores = {raw_best_lbl: cal_p, other_lbl: 1.0 - cal_p}
            conf = cal_p

        pred = raw_best_lbl if conf >= threshold else "unknown"
        out.append(
            EvalRecord(
                speaker_id=r.speaker_id,
                split=r.split,
                true_gender=r.true_gender,
                predicted_gender=pred,
                confidence=round(conf, 4) if pred != "unknown" else 0.0,
                audio_quality=quality,
                skipped=False,
                raw_scores=dict(r.raw_scores),
                calibrated_scores=scores if calibrator is not None else {},
                logit_margin=r.logit_margin,
                latency_ms=r.latency_ms,
                quality_metrics=r.quality_metrics,
            )
        )
    return out


def parse_speakers_txt(text: str, subset: str = "dev-clean") -> dict[str, str]:
    """Parse LibriSpeech SPEAKERS.TXT into {speaker_id: 'female'|'male'}."""
    speakers: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        parts = [p.strip() for p in stripped.split("|")]
        if len(parts) < 3:
            continue
        spk_id, sex, spk_subset = parts[0], parts[1].upper(), parts[2]
        if spk_subset != subset:
            continue
        if sex == "F":
            speakers[spk_id] = "female"
        elif sex == "M":
            speakers[spk_id] = "male"
    return speakers


def select_balanced_samples(
    files_by_speaker: dict[str, list[Path]],
    speaker_genders: dict[str, str],
    max_per_speaker: int = 10,
    cal_fraction: float = 0.3,
    seed: int = 42,
) -> list[SampleItem]:
    """Balance female/male counts, cap clips per speaker, and keep speakers disjoint across splits."""
    if max_per_speaker <= 0:
        raise ValueError("max_per_speaker must be positive")
    if not 0.0 <= cal_fraction < 1.0:
        raise ValueError("cal_fraction must be in [0, 1)")

    rng = random.Random(seed)
    by_gender: dict[str, list[str]] = {"female": [], "male": []}
    for spk_id in sorted(files_by_speaker.keys()):
        gender = speaker_genders.get(spk_id)
        if gender in by_gender and files_by_speaker[spk_id]:
            by_gender[gender].append(spk_id)

    n_spk_per_class = min(len(by_gender["female"]), len(by_gender["male"]))
    if n_spk_per_class == 0:
        return []

    selected_by_gender: dict[str, list[SampleItem]] = {"female": [], "male": []}
    for gender in ("female", "male"):
        spks = list(by_gender[gender])
        rng.shuffle(spks)
        chosen_spks = sorted(spks[:n_spk_per_class])
        n_cal = int(round(n_spk_per_class * cal_fraction))
        if cal_fraction > 0.0 and n_spk_per_class >= 2:
            n_cal = max(1, min(n_spk_per_class - 1, n_cal))
        cal_spks = set(chosen_spks[:n_cal])

        for spk_id in chosen_spks:
            split = "cal_fit" if spk_id in cal_spks else "eval"
            clips = sorted(files_by_speaker[spk_id])
            rng.shuffle(clips)
            for clip_path in clips[:max_per_speaker]:
                selected_by_gender[gender].append(
                    SampleItem(
                        path=clip_path,
                        speaker_id=spk_id,
                        gender=gender,
                        split=split,
                    )
                )

    balanced_count = min(
        len(selected_by_gender["female"]),
        len(selected_by_gender["male"]),
    )
    items = (
        selected_by_gender["female"][:balanced_count]
        + selected_by_gender["male"][:balanced_count]
    )
    items.sort(key=lambda item: (item.split, item.gender, item.speaker_id, str(item.path)))
    return items


def download_resumable(
    url: str,
    dest_path: Path,
    max_retries: int = 4,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a file using HTTP Range requests so partial downloads resume cleanly."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    for attempt in range(max_retries):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers: dict[str, str] = {}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                total_header = resp.headers.get("Content-Length")
                expected_remaining = int(total_header) if total_header else None
                with open(part_path, mode) as fh:
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        fh.write(buf)
                if expected_remaining is not None:
                    expected_total = (
                        existing + expected_remaining if mode == "ab" else expected_remaining
                    )
                    if part_path.stat().st_size != expected_total:
                        raise IOError(
                            f"Incomplete download: got {part_path.stat().st_size}, expected {expected_total}"
                        )
            part_path.replace(dest_path)
            return dest_path
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing > 0:
                part_path.replace(dest_path)
                return dest_path
            if attempt == max_retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, IOError):
            if attempt == max_retries - 1:
                raise
        time.sleep(1.5 * (attempt + 1))

    return dest_path


def prepare_librispeech_dev_clean(
    data_dir: Path = DEFAULT_DATA_DIR,
    url: str = LIBRISPEECH_DEV_CLEAN_URL,
) -> tuple[dict[str, list[Path]], dict[str, str]]:
    """Ensure LibriSpeech dev-clean is downloaded & extracted, returning files and genders."""
    archive_path = data_dir / "dev-clean.tar.gz"
    root_dir = data_dir / "LibriSpeech"
    speakers_file = root_dir / "SPEAKERS.TXT"
    dev_clean_dir = root_dir / "dev-clean"

    if not (speakers_file.exists() and dev_clean_dir.exists()):
        download_resumable(url, archive_path)
        data_dir.mkdir(parents=True, exist_ok=True)
        resolved_base = data_dir.resolve()
        with tarfile.open(archive_path, "r:gz") as tf:
            members = []
            for member in tf.getmembers():
                target = (data_dir / member.name).resolve()
                if not str(target).startswith(str(resolved_base)):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
                if member.name == "LibriSpeech/SPEAKERS.TXT" or member.name.startswith(
                    "LibriSpeech/dev-clean/"
                ):
                    members.append(member)
            tf.extractall(data_dir, members=members)

    speaker_genders = parse_speakers_txt(
        speakers_file.read_text(encoding="utf-8"),
        subset="dev-clean",
    )
    files_by_speaker: dict[str, list[Path]] = defaultdict(list)
    for flac_path in sorted(dev_clean_dir.rglob("*.flac")):
        spk_id = flac_path.relative_to(dev_clean_dir).parts[0]
        files_by_speaker[spk_id].append(flac_path)

    return dict(files_by_speaker), speaker_genders


def _encode_wav_f32(wave: np.ndarray, sr: int) -> bytes:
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
            "pcm_s16le",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=wave.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
    )
    return proc.stdout


def make_noisy_bytes(raw_bytes: bytes, snr_db: float = 10.0, seed: int = 0) -> bytes:
    """Decode clean bytes, add white noise at target SNR, and re-encode to WAV."""
    wave, sr = load_audio(raw_bytes)
    active = wave[np.abs(wave) >= 0.01]
    sig_rms = float(np.sqrt(np.mean((active if active.size else wave) ** 2)))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    rng = np.random.default_rng(seed)
    noisy = np.clip(
        wave + rng.normal(0.0, noise_rms, size=wave.size).astype(np.float32),
        -1.0,
        1.0,
    )
    return _encode_wav_f32(noisy, sr)


def make_phone_8k_bytes(raw_bytes: bytes) -> bytes:
    """Simulate PSTN telephony audio: 300-3400 Hz bandpass + 8 kHz G.711 mu-law WAV."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-af",
            "highpass=f=300,lowpass=f=3400",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-c:a",
            "pcm_mulaw",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=raw_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def collect_unskipped_records(
    samples: list[SampleItem],
    predictor: Predictor,
    condition: str,
    noise_snr_db: float = 10.0,
    seed: int = 42,
) -> list[EvalRecord]:
    """Decode audio, compute quality metrics, and run model unconditionally for gate/calibration analysis."""
    records: list[EvalRecord] = []
    for idx, item in enumerate(samples):
        raw_bytes = item.path.read_bytes()
        if condition == "clean":
            payload = raw_bytes
        elif condition == "noisy":
            payload = make_noisy_bytes(raw_bytes, snr_db=noise_snr_db, seed=seed + idx)
        elif condition == "phone_8k":
            payload = make_phone_8k_bytes(raw_bytes)
        else:
            raise ValueError(f"Unknown condition: {condition}")

        t0 = time.perf_counter()
        wave, sr = load_audio(payload)
        metrics = quality_metrics(wave, sr)
        quality = assess_quality_from_metrics(metrics)
        res = predictor.predict_with_scores(wave, sr, quality="good", metrics=metrics)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_scores = res.raw_scores.get("gender", {})
        best_lbl, best_p = max(raw_scores.items(), key=lambda kv: kv[1])
        records.append(
            EvalRecord(
                speaker_id=item.speaker_id,
                split=item.split,
                true_gender=item.gender,
                predicted_gender=best_lbl,
                confidence=float(best_p),
                audio_quality=quality,
                skipped=False,
                raw_scores=raw_scores,
                calibrated_scores=res.calibrated_scores.get("gender", {}),
                logit_margin=res.logit_margins.get("gender"),
                latency_ms=elapsed_ms,
                quality_metrics=metrics,
            )
        )
    return records


def _print_summary(label: str, summary: dict[str, Any]) -> None:
    print(
        f"  {label:24s} cov={summary['coverage']:.3f} | "
        f"acc_ans={summary['accuracy_when_answered']:.3f} | "
        f"rec(F/M)={summary['per_class_recall']['female']:.3f}/"
        f"{summary['per_class_recall']['male']:.3f} | "
        f"ECE={summary['ece']:.4f} | Brier={summary['brier']:.4f} | "
        f"qual={summary['quality_counts']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gender model on LibriSpeech dev-clean.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-per-speaker", type=int, default=8)
    parser.add_argument("--cal-fraction", type=float, default=0.3)
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    files_by_speaker, speaker_genders = prepare_librispeech_dev_clean(args.data_dir)
    samples = select_balanced_samples(
        files_by_speaker,
        speaker_genders,
        max_per_speaker=args.max_per_speaker,
        cal_fraction=args.cal_fraction,
        seed=args.seed,
    )
    if not samples:
        raise RuntimeError("No balanced samples found in dataset")

    cal_samples = [s for s in samples if s.split == "cal_fit"]
    eval_samples = [s for s in samples if s.split == "eval"]
    cal_speakers = {s.speaker_id for s in cal_samples}
    eval_speakers = {s.speaker_id for s in eval_samples}
    assert cal_speakers.isdisjoint(eval_speakers)

    print(
        f"Dataset: LibriSpeech dev-clean | "
        f"cal_fit={len(cal_samples)} clips ({len(cal_speakers)} speakers) | "
        f"eval={len(eval_samples)} clips ({len(eval_speakers)} speakers)"
    )

    predictor = Predictor()
    predictor.warmup()

    conditions = ("clean", "noisy", "phone_8k")
    cal_raw_by_cond = {
        cond: collect_unskipped_records(
            cal_samples, predictor, cond, noise_snr_db=args.noise_snr_db, seed=args.seed
        )
        for cond in conditions
    }
    eval_raw_by_cond = {
        cond: collect_unskipped_records(
            eval_samples, predictor, cond, noise_snr_db=args.noise_snr_db, seed=args.seed
        )
        for cond in conditions
    }

    print("\n--- cal_fit speaker analysis (gate rejections vs raw model accuracy) ---")
    for cond in conditions:
        recs = cal_raw_by_cond[cond]
        for gate_name, fn in (
            ("legacy_gate", legacy_assess_quality),
            ("peak_sfm_gate", assess_quality_from_metrics),
        ):
            tier_stats = []
            for tier in ("good", "degraded", "insufficient"):
                sub = [r for r in recs if fn(r.quality_metrics) == tier]
                if sub:
                    raw_acc = sum(
                        1
                        for r in sub
                        if max(r.raw_scores.items(), key=lambda kv: kv[1])[0] == r.true_gender
                    ) / float(len(sub))
                    tier_stats.append(f"{tier}:n={len(sub)},raw_acc={raw_acc:.3f}")
            print(f"  [{cond:8s} {gate_name:13s}] " + " | ".join(tier_stats))

    cal_all_records = [r for cond in conditions for r in cal_raw_by_cond[cond]]
    fitted_calibrator = fit_temperature_calibrator(cal_all_records)
    print(
        f"\nFitted calibrator on cal_fit only: "
        f"temp_intercept={fitted_calibrator.temp_intercept:.4f}, "
        f"temp_flatness_slope={fitted_calibrator.temp_flatness_slope:.4f}"
    )

    print("\n--- Held-out eval speaker comparison (before vs raw-model vs calibrated) ---")
    report: dict[str, Any] = {
        "cal_fit_params": asdict(fitted_calibrator),
        "cal_fit_speakers": sorted(cal_speakers),
        "eval_speakers": sorted(eval_speakers),
        "eval_summaries": {},
    }

    for cond in conditions:
        print(f"[{cond}]")
        recs_eval = eval_raw_by_cond[cond]
        before = apply_policy(recs_eval, calibrator=None, use_legacy_gate=True)
        raw_model = apply_policy(recs_eval, calibrator=None, use_legacy_gate=False)
        calibrated = apply_policy(recs_eval, calibrator=fitted_calibrator, use_legacy_gate=False)

        s_before = summarize_records(before, score_source="raw")
        s_raw = summarize_records(raw_model, score_source="raw")
        s_cal = summarize_records(calibrated, score_source="calibrated")

        _print_summary("before (legacy+raw)", s_before)
        _print_summary("raw_model (new_gate+raw)", s_raw)
        _print_summary("after (new_gate+cal)", s_cal)

        report["eval_summaries"][cond] = {
            "before_legacy_raw": s_before,
            "raw_model_new_gate": s_raw,
            "after_calibrated": s_cal,
        }

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
