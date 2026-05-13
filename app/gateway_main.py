from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import load_group_settings
from app.core.logging import setup_logging
from app.services.gateway import OCRGateway, WorkerEndpoint


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_group_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger("app.gateway")

    gateway = OCRGateway([WorkerEndpoint(name=w.name, url=w.url) for w in settings.workers])
    app.state.group_settings = settings
    app.state.gateway = gateway
    app.state.semaphore = asyncio.Semaphore(settings.max_concurrency)

    logger.info("OCR gateway ready, group=%s workers=%s", settings.name, [w.name for w in settings.workers])
    try:
        yield
    finally:
        await gateway.close()
        logger.info("OCR gateway stopped")


app = FastAPI(
    title="MindOCR OCR Gateway",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    settings = app.state.group_settings
    return {
        "status": "ok",
        "group": settings.name,
        "workers": [{"name": w.name, "device_id": w.device_id, "url": w.url} for w in settings.workers],
    }


@app.post("/ocr/prediction")
async def prediction(request: Request):
    payload: dict[str, Any] = await request.json()
    async with app.state.semaphore:
        body = await app.state.gateway.post_prediction(payload)
    return JSONResponse(status_code=200, content=body)
