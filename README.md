# Caller Attribute Inference — Dialflo Assessment

Backend service and minimal browser UI that infers caller **gender** (`male | female | unknown`) and **language** (ISO 639-1 code or `unknown`) from audio alone, with calibrated gender confidence, audio quality flagging (`good | degraded | insufficient`), HTTP upload (`POST /analyze`), and live WebSocket streaming (`WS /stream`). `age_bracket` remains `"unknown"`.

---

## Model Choices & Licenses

All weights are public, permissive for commercial use, pinned to immutable Hugging Face commit SHAs, and baked into the Docker image at build time (`HF_HUB_OFFLINE=1` at runtime):

| Attribute | Model | Revision | License | Threshold / Calibration |
|---|---|---|---|---|
| **Gender** | [`prithivMLmods/Common-Voice-Gender-Detection`](https://huggingface.co/prithivMLmods/Common-Voice-Gender-Detection) (`Wav2Vec2ForSequenceClassification`, base `facebook/wav2vec2-base-960h`) | `ebbf41293c8dbea45c5bb0de6e3ef77bf89cc2ee` | `apache-2.0` | `0.75` threshold; quality-aware temperature scaling `T(sfm) = exp(0.6049 + 1.1040 * spectral_flatness)` fit on LibriSpeech `cal_fit` speakers |
| **Language** | [`openai/whisper-tiny`](https://huggingface.co/openai/whisper-tiny) (`WhisperForConditionalGeneration`, encoder + single `<|startoftranscript|>` language-token pass only, **no transcription**) | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | `apache-2.0` | `0.50` threshold (selected on FLEURS `dev` speakers from `0.70` provisional); raw softmax across 99 `lang_to_id` tokens |

---

## Running It

### Docker Compose (recommended)

```bash
docker compose up --build
```

Open `http://localhost:8000/` for the browser UI (Live WebSocket streaming, mic recording, or file upload), or call HTTP directly:

```bash
curl -s -F "audio=@samples/sample.wav" http://localhost:8000/analyze
```

### Local Python

Requires Python 3.12+ and `ffmpeg` on `PATH`:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Tests (Offline)

```bash
pytest -v
```

---

## Streaming Protocol (`WS /stream`)

- **Client → Server (binary frames)**: Raw little-endian `float32` (`<f4`) mono PCM at `16000 Hz`.
  - Validated per frame: non-empty, 4-byte aligned, `<= 256 KB`, all samples finite (`NaN`/`Inf` rejected with error JSON + close `1003`).
  - Rolling in-memory buffer capped at `10 s` (`160,000` samples); session duration capped at `120 s`.
  - The browser UI uses an inline `AudioWorklet` (`Resample16kProcessor`) to downsample hardware `AudioContext.sampleRate` (e.g. `48 kHz` / `44.1 kHz`) to `16 kHz` `float32` PCM, flushes any remaining buffered samples on Stop, and releases audio nodes + microphone tracks on stop or error.
- **Client → Server (text frame)**: `{"type": "stop"}` awaits any in-flight partial inference before running final inference on the rolling buffer and closing cleanly (`1000`).
- **Server → Client (JSON)**: Emits `"partial"` updates roughly once per second of new audio (at most 1 in-flight inference task queued at a time) and `"final"` on stop, reusing the same quality gate and `Predictor` pipeline:
  ```json
  {
    "type": "partial|final",
    "contact_id": "uuid",
    "gender": { "prediction": "male|female|unknown", "confidence": 0.9459 },
    "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
    "language": { "prediction": "en", "confidence": 0.9851 },
    "processing_ms": 261,
    "audio_quality": "good|degraded|insufficient",
    "buffered_s": 3.0
  }
  ```

---

## Privacy & Reliability

- **Zero audio persistence**: Multipart HTTP uploads (capped at `10 MB`, including chunked streams without `Content-Length`) are parsed purely in memory via `python-multipart` (`SpooledTemporaryFile` is never used), decoded in memory via `ffmpeg` pipes (`pipe:0` / `pipe:1`), and streaming buffers are cleared on disconnect.
- **Non-PII logging**: Server logs record `contact_id`, quality tier, duration, and stage timings (`decode_ms`, `quality_ms`, `infer_ms`, `total_ms`) without filenames, content-types, headers, or audio data.
- **Graceful failure**: Corrupt/empty uploads return HTTP `200` with `audio_quality="insufficient"` and `"unknown"` attributes; `"insufficient"` audio skips both neural models.

---

## Evaluation & Actual Measurements

### 1. Docker CPU Latency Benchmark (32 × 5s spoken WAV clips via `POST /analyze`)

- **Hardware**: Apple M4 (`10` CPUs, `16 GB` host RAM; Docker Desktop `aarch64` Linux VM with `10` CPUs, `~2.07 GB` RAM)
- **Image size**: `3.12 GB` (`dialflo-submission-api:latest`, CPU-only PyTorch + baked gender & Whisper-tiny weights, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OMP_WAIT_POLICY=PASSIVE`, `interop=1`, parallel gender + language execution, startup `ffmpeg` + 4s model warm-up)
- **Accuracy on benchmark clips (`en`, `es`, `fr`, `de`, `it`; female & male)**: `32 / 32` gender, `32 / 32` language
- **First request (`#1` after boot)**: `664.2 ms` HTTP (`652 ms` server)
- **Warm HTTP latency (`n = 31`)**: `min = 323.9 ms`, **`p50 = 336.2 ms`**, **`p95 = 366.7 ms`**, **`max = 384.5 ms`** (under `500 ms` target)
- **Warm server `processing_ms` (`n = 31`)**: `min = 321 ms`, **`p50 = 334.0 ms`**, **`p95 = 363.5 ms`**, `max = 382 ms`

### 2. Gender Evaluation — LibriSpeech `dev-clean` (`CC-BY-4.0`, speaker-disjoint `12 cal_fit / 28 eval`)

```bash
PYTHONPATH=. python scripts/eval_gender.py --max-per-speaker 8 --save-json eval_results/librispeech_dev_clean.json
```

*(Before/Raw-model ECE & Brier measure uncalibrated `Wav2Vec2` softmax; Calibrated ECE & Brier measure `cal_fit`-fitted temperature-scaled probabilities.)*

| Condition | Mode | Coverage | Acc (Answered) | Recall (F / M) | ECE | Brier | Quality (`good/deg/insuf`) |
|---|---|---|---|---|---|---|---|
| `clean` | Before (legacy + raw) | `0.991` | `0.959` | `0.973 / 0.929` | `0.0381` | `0.0416` | `222 / 2 / 0` |
| `clean` | Raw model (new gate) | `0.991` | `0.959` | `0.973 / 0.929` | `0.0381` | `0.0416` | `222 / 2 / 0` |
| `clean` | **Calibrated (new gate + cal)** | `0.991` | `0.959` | `0.973 / 0.929` | **`0.0181`** | `0.0418` | `222 / 2 / 0` |
| `noisy` (`10 dB`) | Before (legacy + raw) | `0.254` | `0.667` | `0.143 / 0.196` | `0.3092` | `0.2931` | `0 / 64 / 160` |
| `noisy` (`10 dB`) | Raw model (new gate) | `0.929` | `0.755` | `0.455 / 0.946` | `0.2144` | `0.2218` | `0 / 223 / 1` |
| `noisy` (`10 dB`) | **Calibrated (new gate + cal)** | `0.643` | **`0.826`** | `0.134 / 0.929` | **`0.1177`** | **`0.1675`** | `0 / 223 / 1` |
| `phone_8k` (`8 kHz` μ-law) | Before (legacy + raw) | `0.996` | `0.933` | `0.929 / 0.929` | `0.0602` | `0.0652` | `218 / 6 / 0` |
| `phone_8k` (`8 kHz` μ-law) | Raw model (new gate) | `0.996` | `0.933` | `0.929 / 0.929` | `0.0602` | `0.0652` | `218 / 6 / 0` |
| `phone_8k` (`8 kHz` μ-law) | **Calibrated (new gate + cal)** | `0.982` | **`0.936`** | `0.911 / 0.929` | **`0.0233`** | **`0.0617`** | `218 / 6 / 0` |

### 3. Language ID Evaluation — Google FLEURS (`CC-BY-4.0`, `en, es, fr, hi, ta, te`, speaker-disjoint `dev` / `test`)

```bash
PYTHONPATH=. python scripts/eval_language.py --max-per-lang 20 --save-json eval_results/fleurs_language.json
```

Threshold sweep on `dev` speakers (`120` clips × 3 conditions = `360` evaluations) selected **`0.50`** (`0.913` answered accuracy on `dev` vs `0.940` at `0.70` provisional, raising `dev` coverage `0.467 → 0.572`). Held-out `test` results (`120` clips/condition, `20`/language):

| Condition | Threshold | Coverage | Acc | Acc (Ans) | ECE | Multiclass Brier | Per-Language Acc (`en / es / fr / hi / ta / te`) |
|---|---|---|---|---|---|---|---|
| `clean` | `0.70` (prov) | `0.567` | `0.533` | `0.941` | `0.0553` | `0.2852` | `0.35 / 1.00 / 0.95 / 0.30 / 0.40 / 0.20` |
| `clean` | **`0.50` (dev)** | `0.742` | `0.642` | `0.865` | `0.0553` | `0.2852` | `0.35 / 1.00 / 0.95 / 0.65 / 0.55 / 0.35` |
| `noisy` (`10 dB`) | `0.70` (prov) | `0.342` | `0.342` | `1.000` | `0.0861` | `0.5171` | `0.20 / 0.70 / 0.85 / 0.15 / 0.05 / 0.10` |
| `noisy` (`10 dB`) | **`0.50` (dev)** | `0.467` | `0.400` | `0.857` | `0.0861` | `0.5171` | `0.30 / 0.70 / 0.90 / 0.30 / 0.35 / 0.10` |
| `phone_8k` (`8 kHz`) | `0.70` (prov) | `0.525` | `0.500` | `0.952` | `0.0580` | `0.2988` | `0.35 / 0.95 / 0.85 / 0.30 / 0.40 / 0.20` |
| `phone_8k` (`8 kHz`) | **`0.50` (dev)** | `0.658` | `0.575` | `0.873` | `0.0580` | `0.2988` | `0.35 / 0.95 / 0.85 / 0.45 / 0.55 / 0.30` |

---

## Honest Limitations

- **First HTTP request after container boot**: Request `#1` hit `664.2 ms` (above `500 ms`), while all warm requests (`#2–#32`) stayed between `323.9–384.5 ms`.
- **Low-gain recordings & `en_us` FLEURS**: `13/20` FLEURS `en_us` `test` clips were recorded at `-60` to `-64 dBFS` RMS (with clean `21–24 dB` dynamic range) and were rejected by the `-48 dBFS` RMS / `-45 dBFS` active-frame silence gate, capping `en` coverage/accuracy at `0.35`.
- **Indian language accuracy & noise sensitivity**: `openai/whisper-tiny` is notably weaker on Indian languages (`te`, `ta`, `hi`) than `es`/`fr` and degrades sharply under `10 dB` white noise (`te=0.10`, `hi=0.30`, `ta=0.35` at `th=0.50`). A dedicated spoken language-ID model (e.g. `VoxLingua107`) or `whisper-small` would improve Indian language recall at higher CPU/size cost.
- **Noise-induced gender bias**: `10 dB` white noise biases the base `Wav2Vec2` model toward `male` predictions; temperature scaling catches uncertain noisy `female` errors as `"unknown"` (`acc_ans=0.826`), leaving noisy `female` recall low (`0.134`).
- **Simulated degradations & headless mic tests**: Evaluations use synthetic white noise and `ffmpeg` G.711 μ-law telephony simulation rather than real cellular/road-noise calls, and headless Chromium tests used `--use-fake-device-for-media-stream` rather than a physical microphone.

---

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.
