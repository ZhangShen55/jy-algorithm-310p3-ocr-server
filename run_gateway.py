import uvicorn

from app.core.config import load_group_settings


if __name__ == "__main__":
    settings = load_group_settings()
    uvicorn.run(
        "app.gateway_main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        workers=1,
    )
