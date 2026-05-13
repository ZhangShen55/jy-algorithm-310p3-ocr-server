from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


@dataclass(frozen=True)
class InstanceSettings:
    name: str
    device_id: int
    port: int


@dataclass(frozen=True)
class WorkerSettings:
    name: str
    device_id: int
    port: int
    host: str = "127.0.0.1"

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class GroupSettings:
    name: str
    host: str
    port: int
    log_level: str
    max_concurrency: int
    workers: Tuple[WorkerSettings, ...]


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    log_level: str
    max_concurrency: int
    instance: InstanceSettings

    mindocr_root: str
    dict_path: str
    image_tmp_dir: str
    draw_img_save_dir: str

    det_algorithm: str
    rec_algorithm: str
    rec_image_shape: str
    det_limit_type: str
    det_limit_side_len: int
    min_confidence: float


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _config_path(config_path: str | None = None) -> Path:
    return Path(config_path or os.getenv("OCR_CONFIG", "config.toml")).resolve()


def _collect_instances(data: dict[str, Any]) -> list[dict[str, Any]]:
    instances = list(data.get("instances", []))
    for group in data.get("groups", []):
        instances.extend(group.get("workers", []))
    return instances


def load_settings(config_path: str | None = None) -> Settings:
    path = _config_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    data = _read_toml(path)
    server = data.get("server", {})
    model = data.get("model", {})
    instances = _collect_instances(data)

    if not instances:
        raise ValueError("config.toml must define at least one [[instances]]")

    instance_name = os.getenv("OCR_INSTANCE") or server.get("default_instance") or instances[0]["name"]
    selected = next((i for i in instances if i.get("name") == instance_name), None)
    if selected is None:
        raise ValueError(f"instance {instance_name!r} not found in config.toml")

    inst = InstanceSettings(
        name=str(selected["name"]),
        device_id=int(os.getenv("OCR_DEVICE_ID", selected["device_id"])),
        port=int(os.getenv("OCR_PORT", selected.get("port", server.get("port", 8866)))),
    )

    settings = Settings(
        host=str(os.getenv("OCR_HOST", server.get("host", "0.0.0.0"))),
        port=int(os.getenv("OCR_PORT", inst.port)),
        log_level=str(os.getenv("OCR_LOG_LEVEL", server.get("log_level", "info"))),
        max_concurrency=int(os.getenv("OCR_MAX_CONCURRENCY", server.get("max_concurrency", 1))),
        instance=inst,
        mindocr_root=str(model["mindocr_root"]),
        dict_path=str(model["dict_path"]),
        image_tmp_dir=str(model.get("image_tmp_dir", "./runtime/tmp")),
        draw_img_save_dir=str(model.get("draw_img_save_dir", "./runtime/vis")),
        det_algorithm=str(model.get("det_algorithm", "DB_PPOCRv3")),
        rec_algorithm=str(model.get("rec_algorithm", "SVTR_PPOCRv3_CH")),
        rec_image_shape=str(model.get("rec_image_shape", "3,48,320")),
        det_limit_type=str(model.get("det_limit_type", "max")),
        det_limit_side_len=int(model.get("det_limit_side_len", 960)),
        min_confidence=float(model.get("min_confidence", 0.0)),
    )

    _validate_paths(settings)
    return settings


def load_group_settings(config_path: str | None = None) -> GroupSettings:
    path = _config_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    data = _read_toml(path)
    server = data.get("server", {})
    groups = data.get("groups", [])
    if not groups:
        raise ValueError("config.toml must define at least one [[groups]]")

    group_name = os.getenv("OCR_GROUP") or server.get("default_group") or groups[0]["name"]
    selected = next((g for g in groups if g.get("name") == group_name), None)
    if selected is None:
        raise ValueError(f"group {group_name!r} not found in config.toml")

    workers = tuple(
        WorkerSettings(
            name=str(worker["name"]),
            device_id=int(worker["device_id"]),
            port=int(worker["port"]),
            host=str(worker.get("host", "127.0.0.1")),
        )
        for worker in selected.get("workers", [])
    )
    if not workers:
        raise ValueError(f"group {group_name!r} must define at least one worker")

    return GroupSettings(
        name=str(selected["name"]),
        host=str(os.getenv("OCR_HOST", selected.get("host", server.get("host", "0.0.0.0")))),
        port=int(os.getenv("OCR_PORT", selected.get("port", server.get("port", 8866)))),
        log_level=str(os.getenv("OCR_LOG_LEVEL", server.get("log_level", "info"))),
        max_concurrency=int(os.getenv("OCR_MAX_CONCURRENCY", selected.get("max_concurrency", server.get("max_concurrency", 1)))),
        workers=workers,
    )


def _validate_paths(settings: Settings) -> None:
    if not Path(settings.mindocr_root).exists():
        raise FileNotFoundError(f"mindocr_root not found: {settings.mindocr_root}")
    if not Path(settings.dict_path).exists():
        raise FileNotFoundError(f"dict_path not found: {settings.dict_path}")
    Path(settings.image_tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.draw_img_save_dir).mkdir(parents=True, exist_ok=True)
