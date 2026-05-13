from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.router import api_router
from app.core.ascend_runtime import ensure_ascend_runtime_env
from app.core.config import load_settings
from app.core.logging import setup_logging
from app.core.state import runtime_state
from app.services.ocr_engine import MindOCREngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_ascend_runtime_env()
    settings = load_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger("app.main")

    logger.info("initializing OCR engine, instance=%s device_id=%s", settings.instance.name, settings.instance.device_id)

    runtime_state.settings = settings
    runtime_state.semaphore = asyncio.Semaphore(settings.max_concurrency)
    runtime_state.engine = MindOCREngine(settings)

    logger.info("OCR engine ready")
    yield
    logger.info("OCR service stopped")


app = FastAPI(
    title="MindOCR OCR Backend",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(api_router)
