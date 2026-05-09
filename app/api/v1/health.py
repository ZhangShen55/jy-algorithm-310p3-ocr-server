from fastapi import APIRouter

from app.core.state import runtime_state
from app.schemas.ocr import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    settings = runtime_state.settings
    if settings is None:
        return HealthResponse(status="starting", instance="", device_id=-1)
    return HealthResponse(status="ok", instance=settings.instance.name, device_id=settings.instance.device_id)
