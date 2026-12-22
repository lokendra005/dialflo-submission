"""POST /analyze — take caller audio, return estimated attributes.

Decodes multipart uploads strictly in memory (capped at 10 MB, including chunked/
streamed bodies, with zero disk spilling), runs quality assessment and CPU
inference off the event loop, and fails gracefully on bad audio or model errors.

Privacy: uploaded bytes exist only in request-scoped memory and are never written
to disk or logged; timing logs exclude filenames, headers, and audio metadata.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import io
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any
import uuid
import wave as stdlib_wave

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import numpy as np
from python_multipart.multipart import FormParserError, MultipartParser, parse_options_header

from app.audio import (
    TARGET_SR,
    AudioDecodeError,
    assess_quality_from_metrics,
    load_audio,
    quality_metrics,
)
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute

logger = logging.getLogger("dialflo.api")
if logger.level == logging.NOTSET:
    logger.setLevel(logging.INFO)
if not logger.handlers and not logging.getLogger().handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    logger.addHandler(_handler)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB audio payload cap
MAX_MULTIPART_OVERHEAD_BYTES = 64 * 1024  # Framing slack for boundaries/headers
MAX_REQUEST_BODY_BYTES = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES
MAX_HEADER_BYTES = 16 * 1024

STREAM_ROLLING_SECONDS = 10.0
STREAM_MAX_BUFFER_SAMPLES = int(STREAM_ROLLING_SECONDS * TARGET_SR)
STREAM_EMIT_INTERVAL_SAMPLES = TARGET_SR  # 1 second of 16 kHz audio
STREAM_MAX_FRAME_BYTES = 256 * 1024  # 65,536 float32 samples (~4.1s max per frame)
STREAM_MAX_SESSION_SECONDS = 120.0
STREAM_MAX_TOTAL_SAMPLES = int(STREAM_MAX_SESSION_SECONDS * TARGET_SR)


class _UploadTooLargeError(Exception):
    """Raised mid-stream when an upload exceeds MAX_UPLOAD_BYTES."""


class _MalformedMultipartError(Exception):
    """Raised when multipart framing or headers are invalid."""


def _empty_attrs() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


def _parse_multipart_boundary(content_type: str) -> bytes:
    media_type, params = parse_options_header(content_type)
    if media_type.lower() != b"multipart/form-data":
        raise HTTPException(
            status_code=400,
            detail="Content-Type must be multipart/form-data",
        )
    boundary = params.get(b"boundary")
    if not boundary:
        raise HTTPException(status_code=400, detail="Missing multipart boundary")
    return boundary


async def _read_multipart_audio(request: Request) -> bytes:
    """Stream multipart body purely in memory without disk spilling and enforce 10 MB cap."""
    raw_content_length = request.headers.get("content-length")
    if raw_content_length is not None:
        try:
            content_length = int(raw_content_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length") from exc
        if content_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length")
        if content_length > MAX_REQUEST_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {MAX_UPLOAD_BYTES} byte limit",
            )

    boundary = _parse_multipart_boundary(request.headers.get("content-type", ""))

    audio_buf = bytearray()
    saw_audio = False
    is_audio_part = False
    audio_part_ended = False
    saw_multipart_end = False
    non_audio_part_bytes = 0
    partial_name = bytearray()
    partial_val = bytearray()
    content_disposition = b""

    def on_part_begin() -> None:
        nonlocal is_audio_part, non_audio_part_bytes, content_disposition
        is_audio_part = False
        non_audio_part_bytes = 0
        content_disposition = b""
        partial_name.clear()
        partial_val.clear()

    def on_header_field(data: bytes, start: int, end: int) -> None:
        if len(partial_name) + (end - start) > MAX_HEADER_BYTES:
            raise _MalformedMultipartError("Multipart header name too large")
        partial_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        if len(partial_val) + (end - start) > MAX_HEADER_BYTES:
            raise _MalformedMultipartError("Multipart header value too large")
        partial_val.extend(data[start:end])

    def on_header_end() -> None:
        nonlocal content_disposition
        if bytes(partial_name).lower() == b"content-disposition":
            content_disposition = bytes(partial_val)
        partial_name.clear()
        partial_val.clear()

    def on_headers_finished() -> None:
        nonlocal is_audio_part, saw_audio
        if not content_disposition:
            raise _MalformedMultipartError("Missing Content-Disposition header")
        _, options = parse_options_header(content_disposition)
        raw_name = options.get(b"name")
        if raw_name is None:
            raise _MalformedMultipartError("Missing multipart field name")
        field_name = raw_name.decode("utf-8", errors="replace")
        if field_name == "audio":
            if saw_audio:
                raise _MalformedMultipartError("Multiple 'audio' parts are not supported")
            saw_audio = True
            is_audio_part = True

    def on_part_data(data: bytes, start: int, end: int) -> None:
        nonlocal non_audio_part_bytes
        chunk_len = end - start
        if is_audio_part:
            if len(audio_buf) + chunk_len > MAX_UPLOAD_BYTES:
                raise _UploadTooLargeError()
            audio_buf.extend(data[start:end])
        else:
            non_audio_part_bytes += chunk_len
            if non_audio_part_bytes > MAX_MULTIPART_OVERHEAD_BYTES:
                raise _UploadTooLargeError()

    def on_part_end() -> None:
        nonlocal audio_part_ended
        if is_audio_part:
            audio_part_ended = True

    def on_end() -> None:
        nonlocal saw_multipart_end
        saw_multipart_end = True

    callbacks = {
        "on_part_begin": on_part_begin,
        "on_header_field": on_header_field,
        "on_header_value": on_header_value,
        "on_header_end": on_header_end,
        "on_headers_finished": on_headers_finished,
        "on_part_data": on_part_data,
        "on_part_end": on_part_end,
        "on_end": on_end,
    }
    parser = MultipartParser(boundary, callbacks)

    expected_content_length = int(raw_content_length) if raw_content_length is not None else None
    total_body_bytes = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_body_bytes += len(chunk)
            if total_body_bytes > MAX_REQUEST_BODY_BYTES:
                raise _UploadTooLargeError()
            parser.write(chunk)
        parser.finalize()
    except _UploadTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds {MAX_UPLOAD_BYTES} byte limit",
        ) from exc
    except (_MalformedMultipartError, FormParserError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Malformed multipart payload") from exc

    if not saw_audio:
        raise HTTPException(status_code=422, detail="Missing 'audio' file field")

    if (
        not audio_part_ended
        or not saw_multipart_end
        or (expected_content_length is not None and total_body_bytes != expected_content_length)
    ):
        raise HTTPException(status_code=400, detail="Incomplete multipart payload")

    return bytes(audio_buf)


def _run_pipeline(
    raw: bytes,
    predictor: Predictor,
    t_start: float,
) -> AnalyzeResponse:
    contact_id = str(uuid.uuid4())

    t_dec0 = time.perf_counter()
    try:
        wave, sr = load_audio(raw)
    except AudioDecodeError:
        decode_ms = int((time.perf_counter() - t_dec0) * 1000)
        total_ms = int((time.perf_counter() - t_start) * 1000)
        logger.info(
            "analyze contact_id=%s outcome=decode_error audio_quality=insufficient "
            "decode_ms=%d quality_ms=0 infer_ms=0 total_ms=%d",
            contact_id,
            decode_ms,
            total_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=total_ms,
            audio_quality="insufficient",
        )
    decode_ms = int((time.perf_counter() - t_dec0) * 1000)

    t_q0 = time.perf_counter()
    metrics = quality_metrics(wave, sr)
    quality = assess_quality_from_metrics(metrics)
    quality_ms = int((time.perf_counter() - t_q0) * 1000)

    t_inf0 = time.perf_counter()
    outcome = "skipped" if quality == "insufficient" else "ok"
    try:
        result = predictor.predict_with_scores(
            wave,
            sr,
            quality=quality,
            metrics=metrics,
        )
        attrs = result.attributes
    except Exception:
        logger.exception("Inference failed for contact_id=%s", contact_id)
        attrs = _empty_attrs()
        outcome = "inference_error"
    infer_ms = int((time.perf_counter() - t_inf0) * 1000)
    total_ms = int((time.perf_counter() - t_start) * 1000)

    logger.info(
        "analyze contact_id=%s outcome=%s audio_quality=%s duration_s=%.3f "
        "decode_ms=%d quality_ms=%d infer_ms=%d total_ms=%d",
        contact_id,
        outcome,
        quality,
        metrics["duration_s"],
        decode_ms,
        quality_ms,
        infer_ms,
        total_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=total_ms,
        audio_quality=quality,
    )


def _run_stream_inference(
    wave: np.ndarray,
    predictor: Predictor,
    contact_id: str,
    event_type: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if wave.size == 0:
        total_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "type": event_type,
            "contact_id": contact_id,
            "gender": Attribute().model_dump(),
            "age_bracket": Attribute().model_dump(),
            "language": Attribute().model_dump(),
            "processing_ms": total_ms,
            "audio_quality": "insufficient",
            "buffered_s": 0.0,
        }

    metrics = quality_metrics(wave, TARGET_SR)
    quality = assess_quality_from_metrics(metrics)
    try:
        result = predictor.predict_with_scores(
            wave,
            TARGET_SR,
            quality=quality,
            metrics=metrics,
        )
        attrs = result.attributes
    except Exception:
        logger.exception("Stream inference failed for contact_id=%s", contact_id)
        attrs = _empty_attrs()

    total_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "type": event_type,
        "contact_id": contact_id,
        "gender": attrs["gender"].model_dump(),
        "age_bracket": attrs["age_bracket"].model_dump(),
        "language": attrs["language"].model_dump(),
        "processing_ms": total_ms,
        "audio_quality": quality,
        "buffered_s": round(float(wave.size) / float(TARGET_SR), 2),
    }


def _warmup_decoder() -> None:
    """Decode a tiny in-memory WAV so ffmpeg shared libraries are warm before request #1."""
    buf = io.BytesIO()
    with stdlib_wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    try:
        load_audio(buf.getvalue())
    except AudioDecodeError:
        pass


def _init_and_warm_predictor() -> Predictor:
    _warmup_decoder()
    pred = Predictor()
    pred.warmup()
    return pred


def create_app(predictor: Predictor | None = None) -> FastAPI:
    """Create the FastAPI application, optionally injecting a prebuilt Predictor."""
    init_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            await asyncio.to_thread(_warmup_decoder)
            await asyncio.to_thread(predictor.warmup)
            application.state.predictor = predictor
        else:
            existing = getattr(application.state, "predictor", None)
            if existing is not None:
                await asyncio.to_thread(existing.warmup)
            else:
                application.state.predictor = await asyncio.to_thread(
                    _init_and_warm_predictor
                )
        try:
            yield
        finally:
            active_pred = getattr(application.state, "predictor", None)
            if predictor is None and active_pred is not None and hasattr(active_pred, "close"):
                active_pred.close()
            application.state.predictor = None

    application = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)
    application.state.predictor = None

    async def _get_predictor() -> Predictor:
        pred = getattr(application.state, "predictor", None)
        if pred is not None:
            return pred

        def _lazy_init() -> Predictor:
            with init_lock:
                current = getattr(application.state, "predictor", None)
                if current is not None:
                    return current
                built = predictor if predictor is not None else Predictor()
                built.warmup()
                application.state.predictor = built
                return built

        return await asyncio.to_thread(_lazy_init)

    ui_path = Path(__file__).resolve().parent / "static" / "index.html"
    ui_html = ui_path.read_text(encoding="utf-8")

    @application.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=ui_html)

    @application.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @application.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(request: Request) -> AnalyzeResponse:
        t0 = time.perf_counter()
        raw = await _read_multipart_audio(request)
        pred = await _get_predictor()
        return await asyncio.to_thread(_run_pipeline, raw, pred, t0)

    @application.websocket("/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        contact_id = str(uuid.uuid4())
        pred = await _get_predictor()
        session_start = time.monotonic()

        buffer = np.empty(0, dtype=np.float32)
        total_samples = 0
        samples_since_emit = 0
        partial_count = 0
        infer_task: asyncio.Task[dict[str, Any]] | None = None
        recv_task: asyncio.Task[dict[str, Any]] | None = None

        async def _send_error_and_close(detail: str, code: int) -> None:
            try:
                await websocket.send_json(
                    {"type": "error", "contact_id": contact_id, "detail": detail}
                )
            except Exception:
                pass
            try:
                await websocket.close(code=code)
            except Exception:
                pass

        try:
            while True:
                if time.monotonic() - session_start > STREAM_MAX_SESSION_SECONDS:
                    await _send_error_and_close("Session duration limit exceeded", 1008)
                    break

                if recv_task is None:
                    recv_task = asyncio.create_task(websocket.receive())

                wait_set: set[asyncio.Task[Any]] = {recv_task}
                if infer_task is not None:
                    wait_set.add(infer_task)

                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=1.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if infer_task is not None and infer_task in done:
                    try:
                        partial_payload = infer_task.result()
                    except Exception:
                        logger.exception("Stream partial task failed contact_id=%s", contact_id)
                        partial_payload = None
                    infer_task = None
                    if partial_payload is not None:
                        await websocket.send_json(partial_payload)
                        partial_count += 1

                if recv_task not in done:
                    continue

                try:
                    msg = recv_task.result()
                except WebSocketDisconnect:
                    break
                finally:
                    recv_task = None

                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if msg_type != "websocket.receive":
                    continue

                raw_bytes = msg.get("bytes")
                text_data = msg.get("text")

                if text_data is not None:
                    try:
                        ctrl = json.loads(text_data)
                    except json.JSONDecodeError:
                        await _send_error_and_close("Invalid control JSON", 1003)
                        break
                    if not isinstance(ctrl, dict) or ctrl.get("type") != "stop":
                        await _send_error_and_close("Unsupported control message", 1003)
                        break

                    if infer_task is not None:
                        try:
                            await infer_task
                        except Exception:
                            logger.exception(
                                "Stream partial task failed before stop contact_id=%s",
                                contact_id,
                            )
                        infer_task = None

                    final_wave = buffer.copy()
                    final_payload = await asyncio.to_thread(
                        _run_stream_inference,
                        final_wave,
                        pred,
                        contact_id,
                        "final",
                    )
                    await websocket.send_json(final_payload)
                    logger.info(
                        "stream contact_id=%s outcome=ok partials=%d buffered_s=%.2f final_ms=%d quality=%s",
                        contact_id,
                        partial_count,
                        final_payload["buffered_s"],
                        final_payload["processing_ms"],
                        final_payload["audio_quality"],
                    )
                    await websocket.close(code=1000)
                    break

                if raw_bytes is None:
                    await _send_error_and_close("Empty WebSocket frame", 1003)
                    break
                if len(raw_bytes) == 0 or len(raw_bytes) % 4 != 0:
                    await _send_error_and_close(
                        "Binary frame must be non-empty 4-byte aligned float32 PCM",
                        1003,
                    )
                    break
                if len(raw_bytes) > STREAM_MAX_FRAME_BYTES:
                    await _send_error_and_close("Binary frame exceeds size limit", 1009)
                    break

                chunk = np.frombuffer(raw_bytes, dtype="<f4")
                if not np.all(np.isfinite(chunk)):
                    await _send_error_and_close("PCM frame contains non-finite samples", 1003)
                    break

                total_samples += chunk.size
                if total_samples > STREAM_MAX_TOTAL_SAMPLES:
                    await _send_error_and_close("Session audio limit exceeded", 1008)
                    break

                if buffer.size == 0:
                    buffer = chunk.astype(np.float32, copy=True)
                else:
                    combined = np.concatenate((buffer, chunk))
                    if combined.size > STREAM_MAX_BUFFER_SAMPLES:
                        buffer = combined[-STREAM_MAX_BUFFER_SAMPLES:].copy()
                    else:
                        buffer = combined

                samples_since_emit += chunk.size
                if samples_since_emit >= STREAM_EMIT_INTERVAL_SAMPLES and infer_task is None:
                    samples_since_emit = 0
                    snap = buffer.copy()
                    infer_task = asyncio.create_task(
                        asyncio.to_thread(
                            _run_stream_inference,
                            snap,
                            pred,
                            contact_id,
                            "partial",
                        )
                    )
        finally:
            buffer = np.empty(0, dtype=np.float32)
            for task in (recv_task, infer_task):
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

    return application


app = create_app()
