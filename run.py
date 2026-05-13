import uvicorn

from app.core.ascend_runtime import ensure_ascend_runtime_env
from app.core.config import load_settings

if __name__ == "__main__":
    ensure_ascend_runtime_env()
    settings = load_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        workers=1,
    )
