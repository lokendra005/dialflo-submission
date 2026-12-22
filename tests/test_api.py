"""Offline API tests for POST /analyze, streaming upload limits, privacy, and warm-up."""
from __future__ import annotations

import asyncio
import io
import logging
import tempfile
import threading
import time
from types import SimpleNamespace
import uuid
import wave as stdlib_wave

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest
import torch

from app.audio import TARGET_SR
from app.inference import Predictor
from app.main import MAX_UPLOAD_BYTES, create_app


class _FakeFeatureExtractor:
    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt", padding: bool = True):
        arr = np.asarray(wave, dtype=np.float32)
        return {"input_values": torch.from_numpy(arr).unsqueeze(0)}


class _FakeModel:
    def __init__(self, logits: list[float], fail: bool = False, delay_s: float = 0.0) -> None:
        self._logits = torch.tensor([logits], dtype=torch.float32)
        self._fail = fail
        self._delay_s = delay_s
        self.config = SimpleNamespace(id2label={0: "female", 1: "male"})
        self.forward_calls = 0
        self.call_threads: list[int] = []

    def to(self, device: str):
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        self.forward_calls += 1
        self.call_threads.append(threading.get_ident())
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._fail:
            raise RuntimeError("simulated model failure")
        return SimpleNamespace(logits=self._logits)


class _FakeLangFeatureExtractor:
    def __call__(self, wave, sampling_rate: int, return_tensors: str = "pt"):
        return {"input_features": torch.zeros((1, 80, 3000), dtype=torch.float32)}


class _FakeLangModel:
    def __init__(self, lang_logits: dict[str, float] | None = None) -> None:
        self.generation_config = SimpleNamespace(
            decoder_start_token_id=50258,
            lang_to_id={"<|en|>": 50259, "<|es|>": 50262},
        )
        vocab_logits = torch.full((1, 1, 50300), -50.0, dtype=torch.float32)
        scores = lang_logits or {"<|en|>": 4.0, "<|es|>": 0.0}
        for tok, tid in self.generation_config.lang_to_id.items():
            vocab_logits[0, 0, tid] = scores.get(tok, 0.0)
        self._logits = vocab_logits

    def to(self, device: str):
        return self

    def eval(self):
        return self

    def __call__(self, input_features=None, decoder_input_ids=None, use_cache=False):
        return SimpleNamespace(logits=self._logits)


def _make_predictor(
    logits: list[float] | None = None,
    fail: bool = False,
    delay_s: float = 0.0,
    lang_logits: dict[str, float] | None = None,
) -> Predictor:
    return Predictor(
        model=_FakeModel(logits or [0.0, 4.0], fail=fail, delay_s=delay_s),
        feature_extractor=_FakeFeatureExtractor(),
        lang_model=_FakeLangModel(lang_logits),
        lang_feature_extractor=_FakeLangFeatureExtractor(),
    )


def _make_wav_bytes(duration_s: float = 2.0, sr: int = TARGET_SR, silent: bool = False) -> bytes:
    n = int(duration_s * sr)
    if silent:
        sig = np.zeros(n, dtype=np.float32)
    else:
        t = np.arange(n, dtype=np.float32) / float(sr)
        raw = (
            0.55 * np.sin(2.0 * np.pi * 145.0 * t)
            + 0.30 * np.sin(2.0 * np.pi * 290.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 435.0 * t)
        )
        env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.5 * t))
        sig = raw * env
        sig[int(0.4 * n) : int(0.55 * n)] *= 0.005
        sig = (sig / np.max(np.abs(sig)) * 0.3).astype(np.float32)

    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with stdlib_wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_healthz():
    with TestClient(create_app(predictor=_make_predictor())) as client:
        res = client.get("/healthz")
        assert res.status_code == 200
        assert res.json() == {"ok": True}


def test_startup_warms_model_by_running_inference():
    pred = _make_predictor([0.0, 2.0])
    assert pred.model.forward_calls == 0

    with TestClient(create_app(predictor=pred)) as client:
        # Startup lifespan must have executed a real forward pass via warmup().
        assert pred.model.forward_calls == 1
        res = client.get("/healthz")
        assert res.status_code == 200


def test_analyze_valid_wav_returns_gender_and_reuses_quality(monkeypatch: pytest.MonkeyPatch):
    pred = _make_predictor([0.0, 4.0])
    seen_qualities: list[str | None] = []
    orig_predict = pred.predict_with_scores

    def spy_predict(wave, sr, quality=None, metrics=None):
        seen_qualities.append(quality)
        return orig_predict(wave, sr, quality=quality, metrics=metrics)

    monkeypatch.setattr(pred, "predict_with_scores", spy_predict)
    wav_bytes = _make_wav_bytes(duration_s=2.0)

    with TestClient(create_app(predictor=pred)) as client:
        res = client.post("/analyze", files={"audio": ("clip.wav", wav_bytes, "audio/wav")})

    assert res.status_code == 200
    body = res.json()
    uuid.UUID(body["contact_id"])
    assert body["audio_quality"] == "good"
    assert body["gender"]["prediction"] == "male"
    assert 0.75 <= body["gender"]["confidence"] < 0.98
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"]["prediction"] == "en"
    assert body["language"]["confidence"] > 0.70
    assert body["processing_ms"] >= 0
    # Startup warmup passes quality="good"; /analyze reuses assessed quality="good".
    assert seen_qualities == ["good", "good"]


def test_analyze_offloads_blocking_work_off_event_loop():
    async def _run() -> None:
        pred = _make_predictor([4.0, 0.0], delay_s=0.15)
        app = create_app(predictor=pred)
        loop_thread_id = threading.get_ident()
        wav_bytes = _make_wav_bytes(duration_s=1.8)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                analyze_task = asyncio.create_task(
                    client.post("/analyze", files={"audio": ("clip.wav", wav_bytes, "audio/wav")})
                )
                await asyncio.sleep(0.02)
                t_h0 = time.perf_counter()
                health_res = await client.get("/healthz")
                health_ms = (time.perf_counter() - t_h0) * 1000
                analyze_res = await analyze_task

        assert health_res.status_code == 200
        assert health_ms < 80.0
        assert analyze_res.status_code == 200
        assert analyze_res.json()["gender"]["prediction"] == "female"
        # Both warmup and /analyze forward pass executed off the event-loop thread.
        assert all(tid != loop_thread_id for tid in pred.model.call_threads)

    asyncio.run(_run())


def test_analyze_handles_bad_audio_and_silence_gracefully():
    pred = _make_predictor([0.0, 2.5])
    with TestClient(create_app(predictor=pred)) as client:
        calls_after_warmup = pred.model.forward_calls

        for fname, payload in [
            ("empty.wav", b""),
            ("corrupt.wav", b"not real audio bytes"),
            ("silent.wav", _make_wav_bytes(duration_s=2.0, silent=True)),
        ]:
            res = client.post("/analyze", files={"audio": (fname, payload, "audio/wav")})
            assert res.status_code == 200
            body = res.json()
            assert body["audio_quality"] == "insufficient"
            assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
            assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
            assert body["language"] == {"prediction": "unknown", "confidence": 0.0}

        # Model was never invoked on any of the bad/silent inputs.
        assert pred.model.forward_calls == calls_after_warmup


def test_analyze_handles_model_failure_gracefully():
    class _WarmupThenFailModel(_FakeModel):
        def __call__(self, **inputs):
            if self.forward_calls >= 1:
                self.forward_calls += 1
                raise RuntimeError("inference boom")
            return super().__call__(**inputs)

    pred = Predictor(
        model=_WarmupThenFailModel([0.0, 4.0]),
        feature_extractor=_FakeFeatureExtractor(),
        lang_model=_FakeLangModel(),
        lang_feature_extractor=_FakeLangFeatureExtractor(),
    )
    wav_bytes = _make_wav_bytes(duration_s=2.0)

    with TestClient(create_app(predictor=pred)) as client:
        res = client.post("/analyze", files={"audio": ("clip.wav", wav_bytes, "audio/wav")})

    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "good"
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_rejects_oversized_upload_with_content_length():
    pred = _make_predictor()
    oversized = b"0" * (MAX_UPLOAD_BYTES + 1)

    with TestClient(create_app(predictor=pred)) as client:
        res = client.post("/analyze", files={"audio": ("big.wav", oversized, "audio/wav")})

    assert res.status_code == 413


def test_analyze_rejects_oversized_streamed_upload_without_content_length():
    async def _run() -> None:
        pred = _make_predictor()
        app = create_app(predictor=pred)
        boundary = b"----dialfloboundary"
        chunks_yielded = 0

        async def streamed_multipart():
            nonlocal chunks_yielded
            yield (
                b"--" + boundary + b"\r\n"
                b'Content-Disposition: form-data; name="audio"; filename="stream.wav"\r\n'
                b"Content-Type: audio/wav\r\n\r\n"
            )
            chunk = b"A" * (512 * 1024)  # 512 KB per chunk
            for _ in range(40):  # Would be 20 MB if not aborted mid-stream
                chunks_yielded += 1
                yield chunk
            yield b"\r\n--" + boundary + b"--\r\n"

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                res = await client.post(
                    "/analyze",
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary.decode()}"},
                    content=streamed_multipart(),
                )

        assert res.status_code == 413
        # Aborted near 10 MB (~20-21 chunks) rather than buffering the full 20 MB stream.
        assert chunks_yielded <= 22

    asyncio.run(_run())


def test_analyze_multipart_never_spills_to_disk(monkeypatch: pytest.MonkeyPatch):
    def forbid_tempfile(*args, **kwargs):
        raise AssertionError("Tempfile creation on disk is forbidden")

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", forbid_tempfile)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", forbid_tempfile)

    # > 2 MB valid WAV (> Starlette's 1 MB SpooledTemporaryFile threshold).
    large_valid_wav = _make_wav_bytes(duration_s=68.0)
    assert len(large_valid_wav) > 2 * 1024 * 1024

    pred = _make_predictor([0.0, 4.0])
    with TestClient(create_app(predictor=pred)) as client:
        res = client.post("/analyze", files={"audio": ("2mb.wav", large_valid_wav, "audio/wav")})

    assert res.status_code == 200
    assert res.json()["gender"]["prediction"] == "male"


def test_analyze_logs_timings_without_audio_or_upload_metadata(caplog: pytest.LogCaptureFixture):
    pred = _make_predictor([4.0, 0.0])
    wav_bytes = _make_wav_bytes(duration_s=2.0)

    with caplog.at_level(logging.INFO, logger="dialflo.api"):
        with TestClient(create_app(predictor=pred)) as client:
            res = client.post(
                "/analyze",
                files={"audio": ("secret-caller-john-doe.wav", wav_bytes, "audio/x-custom-pii")},
            )

    assert res.status_code == 200
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "decode_ms=" in log_text
    assert "quality_ms=" in log_text
    assert "infer_ms=" in log_text
    assert "total_ms=" in log_text
    assert "audio_quality=good" in log_text
    assert "secret-caller-john-doe" not in log_text
    assert "x-custom-pii" not in log_text
    assert "RIFF" not in log_text


def test_analyze_rejects_missing_audio_field_and_non_multipart():
    pred = _make_predictor()
    with TestClient(create_app(predictor=pred)) as client:
        bad_ct = client.post("/analyze", content=b"raw", headers={"Content-Type": "application/octet-stream"})
        assert bad_ct.status_code == 400

        missing_field = client.post("/analyze", files={"other": ("x.txt", b"hello", "text/plain")})
        assert missing_field.status_code == 422


def test_analyze_rejects_incomplete_multipart_uploads():
    async def _run() -> None:
        pred = _make_predictor()
        app = create_app(predictor=pred)
        boundary = "----dialfloincomplete"
        wav_bytes = _make_wav_bytes(duration_s=1.0)

        truncated_no_closing_boundary = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="cut.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes

        missing_closing_dashes = (
            truncated_no_closing_boundary + f"\r\n--{boundary}\r\n".encode()
        )

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for body in (truncated_no_closing_boundary, missing_closing_dashes):
                    res = await client.post(
                        "/analyze",
                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                        content=body,
                    )
                    assert res.status_code == 400

                # Declared Content-Length larger than actual stream delivered.
                async def short_stream():
                    yield truncated_no_closing_boundary + f"\r\n--{boundary}--\r\n".encode()

                res_mismatch = await client.post(
                    "/analyze",
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "Content-Length": str(len(truncated_no_closing_boundary) + 5000),
                    },
                    content=short_stream(),
                )
                assert res_mismatch.status_code == 400

    asyncio.run(_run())


def test_index_serves_dependency_free_ui():
    pred = _make_predictor()
    with TestClient(create_app(predictor=pred)) as client:
        res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "/analyze" in html
    assert "/stream" in html
    assert "AudioWorkletNode" in html
    assert "_flushPending" in html
    assert "live-start-btn" in html
    assert "live-stop-btn" in html
    assert "res-stage" in html
    assert "res-language" in html
    assert "res-language-confidence" in html
    assert "getUserMedia" in html
    assert "getTracks" in html
    assert "textContent" in html
    assert "innerHTML" not in html
    assert "http://" not in html and "https://" not in html


def _make_pcm_f32_samples(duration_s: float, sr: int = TARGET_SR) -> np.ndarray:
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    raw = (
        0.55 * np.sin(2.0 * np.pi * 145.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 290.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 435.0 * t)
    )
    env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.5 * t))
    sig = raw * env
    sig[int(0.4 * n) : int(0.55 * n)] *= 0.005
    return (sig / np.max(np.abs(sig)) * 0.3).astype(np.float32)


def test_stream_emits_partial_and_final_on_stop():
    pred = _make_predictor([0.0, 4.0], lang_logits={"<|en|>": 4.0, "<|es|>": 0.0})
    chunk_1s = _make_pcm_f32_samples(1.0).astype("<f4").tobytes()
    chunk_half_s = _make_pcm_f32_samples(0.5).astype("<f4").tobytes()

    with TestClient(create_app(predictor=pred)) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_bytes(chunk_1s)
            partial1 = ws.receive_json()
            assert partial1["type"] == "partial"
            assert partial1["buffered_s"] == pytest.approx(1.0, abs=0.05)
            assert partial1["gender"]["prediction"] == "male"
            assert partial1["language"]["prediction"] == "en"

            ws.send_bytes(chunk_1s)
            partial2 = ws.receive_json()
            assert partial2["type"] == "partial"
            assert partial2["buffered_s"] == pytest.approx(2.0, abs=0.05)
            assert partial2["contact_id"] == partial1["contact_id"]

            ws.send_bytes(chunk_half_s)
            ws.send_text('{"type": "stop"}')
            final = ws.receive_json()
            assert final["type"] == "final"
            assert final["buffered_s"] == pytest.approx(2.5, abs=0.05)
            assert final["audio_quality"] == "good"
            assert final["gender"]["prediction"] == "male"
            assert final["language"]["prediction"] == "en"


def test_stream_caps_rolling_buffer_at_ten_seconds():
    pred = _make_predictor([4.0, 0.0])
    chunk_1s = _make_pcm_f32_samples(1.0).astype("<f4").tobytes()

    with TestClient(create_app(predictor=pred)) as client:
        with client.websocket_connect("/stream") as ws:
            for _ in range(12):
                ws.send_bytes(chunk_1s)
                # Drain any partial emitted so we finish cleanly.
                time.sleep(0.01)
            ws.send_text('{"type": "stop"}')
            final = None
            for _ in range(15):
                msg = ws.receive_json()
                if msg["type"] == "final":
                    final = msg
                    break
            assert final is not None
            assert final["buffered_s"] == pytest.approx(10.0, abs=0.05)


def test_stream_rejects_invalid_frames_and_non_finite_samples():
    pred = _make_predictor()
    with TestClient(create_app(predictor=pred)) as client:
        # 1. Misaligned frame
        with client.websocket_connect("/stream") as ws:
            ws.send_bytes(b"\x01\x02\x03")
            err = ws.receive_json()
            assert err["type"] == "error"

        # 2. Non-finite sample (NaN)
        with client.websocket_connect("/stream") as ws:
            bad_pcm = np.array([0.1, float("nan"), 0.2, 0.3], dtype="<f4").tobytes()
            ws.send_bytes(bad_pcm)
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "non-finite" in err["detail"].lower()

        # 3. Non-finite sample (+Inf)
        with client.websocket_connect("/stream") as ws:
            inf_pcm = np.array([0.1, float("inf"), 0.2, 0.3], dtype="<f4").tobytes()
            ws.send_bytes(inf_pcm)
            err = ws.receive_json()
            assert err["type"] == "error"

        # 4. Oversized frame (> 256 KB)
        with client.websocket_connect("/stream") as ws:
            ws.send_bytes(b"\x00" * (256 * 1024 + 4))
            err = ws.receive_json()
            assert err["type"] == "error"

        # 5. Malformed control JSON
        with client.websocket_connect("/stream") as ws:
            ws.send_text("not-json")
            err = ws.receive_json()
            assert err["type"] == "error"


def test_stream_bounds_queued_work_and_session_duration(monkeypatch: pytest.MonkeyPatch):
    # Slow model ensures intermediate triggers don't pile up while inference is busy.
    pred = _make_predictor([0.0, 4.0], delay_s=0.12)
    chunk_1s = _make_pcm_f32_samples(1.0).astype("<f4").tobytes()

    with TestClient(create_app(predictor=pred)) as client:
        calls_after_warmup = pred.model.forward_calls
        with client.websocket_connect("/stream") as ws:
            for _ in range(5):
                ws.send_bytes(chunk_1s)
            ws.send_text('{"type": "stop"}')
            final = None
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "final":
                    final = msg
                    break
            assert final is not None
        # At most 1-2 partial inferences plus 1 final instead of 5 queued inferences.
        assert pred.model.forward_calls - calls_after_warmup <= 3

    # Bound total session audio samples.
    monkeypatch.setattr("app.main.STREAM_MAX_TOTAL_SAMPLES", 32000)
    with TestClient(create_app(predictor=_make_predictor())) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_bytes(chunk_1s)
            ws.send_bytes(chunk_1s)
            ws.send_bytes(chunk_1s)
            got_error = False
            for _ in range(5):
                msg = ws.receive_json()
                if msg["type"] == "error":
                    got_error = True
                    assert "limit" in msg["detail"].lower()
                    break
            assert got_error is True


def test_stream_stop_waits_for_running_partial_inference():
    class _ConcurrencyTrackingModel(_FakeModel):
        def __init__(self) -> None:
            super().__init__([0.0, 4.0], delay_s=0.12)
            self._lock = threading.Lock()
            self.active = 0
            self.max_concurrent = 0
            self.started_second_pass = threading.Event()

        def __call__(self, **inputs):
            with self._lock:
                self.active += 1
                self.max_concurrent = max(self.max_concurrent, self.active)
                if self.forward_calls >= 1:  # >= 1 means post-warmup real stream call
                    self.started_second_pass.set()
            try:
                return super().__call__(**inputs)
            finally:
                with self._lock:
                    self.active -= 1

    model = _ConcurrencyTrackingModel()
    pred = Predictor(
        model=model,
        feature_extractor=_FakeFeatureExtractor(),
        lang_model=_FakeLangModel(),
        lang_feature_extractor=_FakeLangFeatureExtractor(),
    )
    chunk_1s = _make_pcm_f32_samples(1.0).astype("<f4").tobytes()

    with TestClient(create_app(predictor=pred)) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_bytes(chunk_1s)
            assert model.started_second_pass.wait(timeout=1.0)
            # Send stop while the partial worker thread is actively inside model().
            ws.send_text('{"type": "stop"}')
            final = ws.receive_json()
            assert final["type"] == "final"

    assert model.max_concurrent == 1
    assert model.forward_calls == 3  # warmup + partial + final, never overlapping
