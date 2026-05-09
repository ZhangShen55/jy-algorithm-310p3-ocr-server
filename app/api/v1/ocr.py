from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.state import runtime_state
from app.schemas.ocr import OCRRequest, OCRResponse
from app.services.ocr_engine import result_to_json_string

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/ocr/prediction", response_model=OCRResponse)
async def prediction(req: OCRRequest):
    try:
        if "image" not in req.key:
            return OCRResponse(err_no=400, err_msg="missing key: image", value=[])

        image_idx = req.key.index("image")
        if image_idx >= len(req.value):
            return OCRResponse(err_no=400, err_msg="missing image value", value=[])

        if runtime_state.engine is None or runtime_state.semaphore is None:
            return OCRResponse(err_no=503, err_msg="OCR engine not ready", value=[])

        async with runtime_state.semaphore:
            results = await asyncio.to_thread(runtime_state.engine.predict_base64, req.value[image_idx])

        return OCRResponse(err_no=0, err_msg="", value=[result_to_json_string(results)])

    except Exception as e:
        logger.exception("OCR prediction failed")
        return JSONResponse(status_code=200, content={"err_no": 500, "err_msg": str(e), "value": []})
