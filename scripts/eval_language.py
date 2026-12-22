"""Multilingual language-ID evaluation harness on Google FLEURS (CC-BY-4.0).

Downloads FLEURS `dev` and `test` audio archives resumably into
`eval_data/fleurs/` (gitignored). Per the FLEURS specification, `dev` and
`test` contain disjoint speaker sets, so threshold selection uses `dev` only
and final reporting uses held-out `test` across clean, noisy, and 8 kHz phone
audio.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import tarfile
import time
from typing import Any

import numpy as np

from app.audio import assess_quality_from_metrics, load_audio, quality_metrics
from app.inference import Predictor
from scripts.eval_gender import (
    compute_ece,
    download_resumable,
    make_noisy_bytes,
    make_phone_8k_bytes,
)

FLEURS_BASE_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
DEFAULT_FLEURS_DIR = Path("eval_data/fleurs")
PROVISIONAL_LANGUAGE_THRESHOLD = 0.70

# Balanced multilingual set: 3 global languages + 3 Indian languages.
DEFAULT_LANG_CONFIGS: dict[str, str] = {
    "en_us": "en",
    "es_419": "es",
    "fr_fr": "fr",
    "hi_in": "hi",
    "ta_in": "ta",
    "te_in": "te",
}


@dataclass(frozen=True)
class LangSample:
    path: Path
    lang_code: str
    split: str  # "dev" | "test"


@dataclass(frozen=True)
class LangEvalRecord:
    lang_code: str
    split: str
    predicted_lang: str
    confidence: float
    audio_quality: str
    skipped: bool
    raw_scores: dict[str, float] = field(default_factory=dict)
    logit_margin: float | None = None
    latency_ms: float = 0.0


def compute_multiclass_brier(
    probs_list: list[dict[str, float]],
    true_labels: list[str],
) -> float:
    """Compute standard multiclass Brier score: mean_i sum_c (p_{i,c} - y_{i,c})^2."""
    n = len(probs_list)
    if n != len(true_labels):
        raise ValueError("probs_list and true_labels must have identical length")
    if n == 0:
        return 0.0
    total = 0.0
    for probs, y_true in zip(probs_list, true_labels):
        # sum_c p_c^2 - 2 * p_{y_true} + 1
        sum_sq = sum(float(p) * float(p) for p in probs.values())
        p_true = float(probs.get(y_true, 0.0))
        total += sum_sq - 2.0 * p_true + 1.0
    return float(total / float(n))


def apply_lang_threshold(
    records: list[LangEvalRecord],
    threshold: float,
) -> list[LangEvalRecord]:
    """Re-apply a confidence threshold to already-scored language records."""
    out: list[LangEvalRecord] = []
    for r in records:
        if r.skipped or not r.raw_scores:
            out.append(r)
            continue
        best_lang, best_p = max(r.raw_scores.items(), key=lambda kv: kv[1])
        pred = best_lang if best_p >= threshold else "unknown"
        out.append(
            LangEvalRecord(
                lang_code=r.lang_code,
                split=r.split,
                predicted_lang=pred,
                confidence=round(float(best_p), 4) if pred != "unknown" else 0.0,
                audio_quality=r.audio_quality,
                skipped=False,
                raw_scores=r.raw_scores,
                logit_margin=r.logit_margin,
                latency_ms=r.latency_ms,
            )
        )
    return out


def summarize_language_records(
    records: list[LangEvalRecord],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute overall and per-language accuracy, coverage, answered accuracy, ECE, and Brier."""
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "answered": 0,
            "scored": 0,
            "coverage": 0.0,
            "accuracy": 0.0,
            "unknown_rate": 0.0,
            "accuracy_when_answered": 0.0,
            "per_language": {},
            "quality_counts": {"good": 0, "degraded": 0, "insufficient": 0},
            "ece": 0.0,
            "brier": 0.0,
        }

    answered = [r for r in records if r.predicted_lang != "unknown"]
    correct_all = sum(1 for r in records if r.predicted_lang == r.lang_code)
    correct_ans = sum(1 for r in answered if r.predicted_lang == r.lang_code)

    langs = sorted({r.lang_code for r in records})
    per_language: dict[str, dict[str, float | int]] = {}
    for code in langs:
        sub = [r for r in records if r.lang_code == code]
        sub_ans = [r for r in sub if r.predicted_lang != "unknown"]
        sub_ok = sum(1 for r in sub if r.predicted_lang == code)
        sub_ok_ans = sum(1 for r in sub_ans if r.predicted_lang == code)
        per_language[code] = {
            "total": len(sub),
            "coverage": len(sub_ans) / float(len(sub)),
            "accuracy": sub_ok / float(len(sub)),
            "accuracy_when_answered": (
                sub_ok_ans / float(len(sub_ans)) if sub_ans else 0.0
            ),
        }

    quality_counts = {"good": 0, "degraded": 0, "insufficient": 0}
    for r in records:
        if r.audio_quality in quality_counts:
            quality_counts[r.audio_quality] += 1

    scored = [r for r in records if not r.skipped and r.raw_scores]
    confs: list[float] = []
    corrs: list[bool] = []
    probs_list: list[dict[str, float]] = []
    true_labels: list[str] = []
    for r in scored:
        best_lang, best_p = max(r.raw_scores.items(), key=lambda kv: kv[1])
        confs.append(float(best_p))
        corrs.append(best_lang == r.lang_code)
        probs_list.append(r.raw_scores)
        true_labels.append(r.lang_code)

    coverage = len(answered) / float(total)
    return {
        "total": total,
        "answered": len(answered),
        "scored": len(scored),
        "coverage": coverage,
        "accuracy": correct_all / float(total),
        "unknown_rate": 1.0 - coverage,
        "accuracy_when_answered": (
            correct_ans / float(len(answered)) if answered else 0.0
        ),
        "per_language": per_language,
        "quality_counts": quality_counts,
        "ece": compute_ece(confs, corrs, n_bins=n_bins),
        "brier": compute_multiclass_brier(probs_list, true_labels),
    }


def select_language_threshold(
    dev_records: list[LangEvalRecord],
    candidates: list[float] | None = None,
    min_answered_accuracy: float = 0.85,
) -> tuple[float, list[dict[str, float]]]:
    """Select the lowest threshold on dev speakers achieving target answered accuracy."""
    grid = candidates or [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    sweep: list[dict[str, float]] = []
    for th in grid:
        gated = apply_lang_threshold(dev_records, threshold=th)
        s = summarize_language_records(gated)
        sweep.append(
            {
                "threshold": float(th),
                "coverage": float(s["coverage"]),
                "accuracy": float(s["accuracy"]),
                "accuracy_when_answered": float(s["accuracy_when_answered"]),
            }
        )

    eligible = [
        row
        for row in sweep
        if row["coverage"] > 0.0 and row["accuracy_when_answered"] >= min_answered_accuracy
    ]
    if eligible:
        # Among thresholds meeting the accuracy target, pick the one maximizing overall accuracy/coverage.
        best = max(eligible, key=lambda r: (r["accuracy"], r["coverage"], -r["threshold"]))
    else:
        best = max(sweep, key=lambda r: (r["accuracy"], r["accuracy_when_answered"]))
    return float(best["threshold"]), sweep


def prepare_fleurs_split(
    fleurs_dir: Path,
    fleurs_locale: str,
    iso_code: str,
    split: str,
    max_clips: int,
    seed: int = 42,
) -> list[LangSample]:
    """Resumably download FLEURS `<locale>/audio/<split>.tar.gz` and extract balanced samples."""
    lang_dir = fleurs_dir / fleurs_locale
    archive_path = lang_dir / f"{split}.tar.gz"
    extracted_marker = lang_dir / f".{split}_{max_clips}_{seed}.done"
    audio_dir = lang_dir / split

    if not (extracted_marker.exists() and audio_dir.exists()):
        url = f"{FLEURS_BASE_URL}/{fleurs_locale}/audio/{split}.tar.gz"
        print(f"Preparing {fleurs_locale}/{split}...", flush=True)
        download_resumable(url, archive_path)

        lang_dir.mkdir(parents=True, exist_ok=True)
        resolved_base = lang_dir.resolve()
        with tarfile.open(archive_path, "r:gz") as tf:
            wav_members = []
            for member in tf.getmembers():
                target = (lang_dir / member.name).resolve()
                if not str(target).startswith(str(resolved_base)):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
                if member.isfile() and member.name.endswith(".wav"):
                    wav_members.append(member)
            wav_members.sort(key=lambda m: m.name)
            rng = random.Random(f"{seed}:{fleurs_locale}:{split}")
            rng.shuffle(wav_members)
            chosen = wav_members[:max_clips]
            tf.extractall(lang_dir, members=chosen)
        extracted_marker.write_text(str(len(chosen)), encoding="utf-8")

    wavs = sorted(audio_dir.rglob("*.wav"))
    rng = random.Random(f"{seed}:{fleurs_locale}:{split}")
    rng.shuffle(wavs)
    return [
        LangSample(path=p, lang_code=iso_code, split=split)
        for p in wavs[:max_clips]
    ]


def evaluate_language_condition(
    samples: list[LangSample],
    predictor: Predictor,
    condition: str,
    noise_snr_db: float = 10.0,
    seed: int = 42,
) -> list[LangEvalRecord]:
    """Run existing decode + quality + Predictor language ID across one audio condition."""
    records: list[LangEvalRecord] = []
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
        res = predictor.predict_with_scores(wave, sr, quality=quality, metrics=metrics)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        lang_attr = res.attributes["language"]
        records.append(
            LangEvalRecord(
                lang_code=item.lang_code,
                split=item.split,
                predicted_lang=lang_attr.prediction,
                confidence=lang_attr.confidence,
                audio_quality=quality,
                skipped=res.skipped,
                raw_scores=res.raw_scores.get("language", {}),
                logit_margin=res.logit_margins.get("language"),
                latency_ms=elapsed_ms,
            )
        )
    return records


def compare_thresholds(
    records: list[LangEvalRecord],
    selected_threshold: float,
    provisional_threshold: float = PROVISIONAL_LANGUAGE_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Explicitly compare provisional 0.70 against selected threshold on scored records."""
    recs_prov = apply_lang_threshold(records, threshold=provisional_threshold)
    recs_sel = apply_lang_threshold(records, threshold=selected_threshold)
    return {
        "provisional": summarize_language_records(recs_prov),
        "selected": summarize_language_records(recs_sel),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate language ID on FLEURS (disjoint dev/test speakers)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_FLEURS_DIR)
    parser.add_argument("--max-per-lang", type=int, default=25)
    parser.add_argument("--noise-snr-db", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    dev_samples: list[LangSample] = []
    test_samples: list[LangSample] = []
    for locale, iso in DEFAULT_LANG_CONFIGS.items():
        dev_samples.extend(
            prepare_fleurs_split(args.data_dir, locale, iso, "dev", args.max_per_lang, args.seed)
        )
        test_samples.extend(
            prepare_fleurs_split(args.data_dir, locale, iso, "test", args.max_per_lang, args.seed)
        )

    print(
        f"Dataset: Google FLEURS ({','.join(DEFAULT_LANG_CONFIGS.values())}) | "
        f"dev={len(dev_samples)} clips | test={len(test_samples)} clips (speaker-disjoint splits)"
    )

    predictor = Predictor()
    predictor.warmup()

    conditions = ("clean", "noisy", "phone_8k")
    dev_by_cond = {
        cond: evaluate_language_condition(
            dev_samples, predictor, cond, noise_snr_db=args.noise_snr_db, seed=args.seed
        )
        for cond in conditions
    }
    test_by_cond = {
        cond: evaluate_language_condition(
            test_samples, predictor, cond, noise_snr_db=args.noise_snr_db, seed=args.seed
        )
        for cond in conditions
    }

    dev_all = [r for cond in conditions for r in dev_by_cond[cond]]
    chosen_th, sweep = select_language_threshold(dev_all, min_answered_accuracy=0.85)
    print(
        f"\nThreshold sweep on FLEURS dev only "
        f"(baseline={PROVISIONAL_LANGUAGE_THRESHOLD:.2f}):"
    )
    for row in sweep:
        print(
            f"  th={row['threshold']:.2f}: cov={row['coverage']:.3f} | "
            f"acc={row['accuracy']:.3f} | acc_ans={row['accuracy_when_answered']:.3f}"
        )
    print(f"Selected threshold from dev: {chosen_th:.2f}")

    report: dict[str, Any] = {
        "dev_threshold_sweep": sweep,
        "selected_threshold": chosen_th,
        "provisional_threshold": PROVISIONAL_LANGUAGE_THRESHOLD,
        "test_summaries": {},
    }

    print("\n--- Held-out FLEURS test speaker reporting ---")
    for cond in conditions:
        compared = compare_thresholds(
            test_by_cond[cond],
            selected_threshold=chosen_th,
            provisional_threshold=PROVISIONAL_LANGUAGE_THRESHOLD,
        )
        s_prov = compared["provisional"]
        s_sel = compared["selected"]

        print(f"[{cond}]")
        for label, s in (
            (f"baseline(th={PROVISIONAL_LANGUAGE_THRESHOLD:.2f})", s_prov),
            (f"selected(th={chosen_th:.2f})", s_sel),
        ):
            per_lang_str = " ".join(
                f"{k}:{v['accuracy']:.2f}(cov={v['coverage']:.2f})"
                for k, v in s["per_language"].items()
            )
            print(
                f"  {label:24s} cov={s['coverage']:.3f} | acc={s['accuracy']:.3f} | "
                f"acc_ans={s['accuracy_when_answered']:.3f} | "
                f"ECE={s['ece']:.4f} | Brier={s['brier']:.4f} | {per_lang_str}"
            )
        report["test_summaries"][cond] = compared

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
