from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class WorkerEndpoint:
    name: str
    url: str


class RoundRobinWorkerPool:
    def __init__(self, workers: list[WorkerEndpoint]):
        if not workers:
            raise ValueError("workers must not be empty")
        self._workers = workers
        self._counter = itertools.count()
        self._lock = threading.Lock()

    def next_worker(self) -> WorkerEndpoint:
        with self._lock:
            idx = next(self._counter) % len(self._workers)
            return self._workers[idx]

    @property
    def workers(self) -> list[WorkerEndpoint]:
        return list(self._workers)


class OCRGateway:
    def __init__(self, workers: list[WorkerEndpoint], timeout: float = 120.0):
        self._pool = RoundRobinWorkerPool(workers)
        self._client = httpx.AsyncClient(timeout=timeout)

    @property
    def workers(self) -> list[WorkerEndpoint]:
        return self._pool.workers

    async def close(self) -> None:
        await self._client.aclose()

    async def post_prediction(self, payload: dict[str, Any]) -> dict[str, Any]:
        worker = self._pool.next_worker()
        try:
            resp = await self._client.post(f"{worker.url}/ocr/prediction", json=payload)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return {"err_no": 502, "err_msg": f"worker {worker.name} request failed: {e}", "value": []}
