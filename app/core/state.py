from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.core.config import Settings
from app.services.ocr_engine import MindOCREngine


@dataclass
class RuntimeState:
    settings: Settings | None = None
    engine: MindOCREngine | None = None
    semaphore: asyncio.Semaphore | None = None


runtime_state = RuntimeState()
