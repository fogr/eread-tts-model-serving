# app/main.py
"""FastAPI app exposing VieNeu-TTS synthesis. Routes depend on the Engine protocol."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse

from app.audio import MEDIA_TYPES, SUPPORTED_FORMATS
from app.deps import get_engine
from app.engine import Engine
from app.schemas import HealthOut, ModelOut, SynthesizeRequest, VoiceOut

logger = logging.getLogger("vieneu-serving")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Best-effort eager model load so the first request isn't slow. Never crashes boot.

    Not triggered by the API tests: the fixture builds ``TestClient(app)`` without a
    ``with`` block, so lifespan startup never runs and the model is never loaded.
    """
    # uvicorn configures its own loggers but NOT the root logger, so our INFO lines
    # are dropped by default. Borrow uvicorn's handlers/format so they surface.
    uvicorn_handlers = logging.getLogger("uvicorn").handlers
    if uvicorn_handlers:
        logger.handlers = uvicorn_handlers
        logger.propagate = False
    logger.setLevel(logging.INFO)
    try:
        engine = get_engine()
        warmup = getattr(engine, "warmup", None)
        if callable(warmup):
            warmup()
    except Exception:  # noqa: BLE001 — degrade to lazy load on first request
        logger.exception("startup warmup failed; model will load on first request")
    yield


app = FastAPI(title="eread-tts-model-serving", version="0.1.0", lifespan=lifespan)


@app.get("/healthz", response_model=HealthOut)
def healthz(engine: Engine = Depends(get_engine)) -> HealthOut:
    return HealthOut(status="ok", model_loaded=engine.ready())


@app.get("/v1/model", response_model=ModelOut)
def model(engine: Engine = Depends(get_engine)) -> ModelOut:
    return ModelOut(
        model_version=engine.model_version,
        device=engine.device,
        backbone_repo=engine.backbone_repo,
    )


@app.get("/v1/voices", response_model=list[VoiceOut])
def voices(engine: Engine = Depends(get_engine)) -> list[VoiceOut]:
    return engine.voices()


def _validate_format(fmt: str) -> None:
    if fmt not in SUPPORTED_FORMATS:
        supported = ", ".join(repr(f) for f in SUPPORTED_FORMATS)
        raise HTTPException(status_code=400, detail=f"unsupported format {fmt!r}; supported: {supported}")


@app.post("/v1/synthesize")
def synthesize(req: SynthesizeRequest, engine: Engine = Depends(get_engine)) -> Response:
    _validate_format(req.format)
    t0 = time.perf_counter()
    try:
        data = engine.synth(req.text, req.voice_id, req.speed, req.format)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"unknown voice or bad input: {exc}")
    except RuntimeError as exc:
        logger.exception("synthesis failed")
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}")
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "synthesize ok: %d chars, voice=%s, format=%s -> %d bytes in %.0f ms",
        len(req.text), req.voice_id, req.format, len(data), elapsed_ms,
    )
    return Response(content=data, media_type=MEDIA_TYPES[req.format])


@app.post("/v1/synthesize/stream")
def synthesize_stream(req: SynthesizeRequest, engine: Engine = Depends(get_engine)) -> StreamingResponse:
    _validate_format(req.format)
    try:
        frames = engine.synth_stream(req.text, req.voice_id, req.speed, req.format)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"unknown voice or bad input: {exc}")
    except RuntimeError as exc:
        logger.exception("synthesis failed")
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}")
    return StreamingResponse(frames, media_type=MEDIA_TYPES[req.format])


