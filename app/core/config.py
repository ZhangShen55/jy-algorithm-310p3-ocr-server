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

    # MindOCR 本地权重目录；未设置则走 MindOCR 默认预训练下载逻辑。
    det_model_dir: str | None
    rec_model_dir: str | None
    cls_model_dir: str | None


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _config_path(config_path: str | None = None) -> Path:
    return Path(config_path or os.getenv("OCR_CONFIG", "config.toml")).resolve()


def _resolve_config_path(config_parent: Path, value: str) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = (config_parent / path).resolve()
    return str(path)


def _resolve_optional_dir(config_parent: Path, value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (config_parent / path).resolve()
    return str(path)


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

    config_parent = path.parent
    settings = Settings(
        host=str(os.getenv("OCR_HOST", server.get("host", "0.0.0.0"))),
        port=int(os.getenv("OCR_PORT", inst.port)),
        log_level=str(os.getenv("OCR_LOG_LEVEL", server.get("log_level", "info"))),
        max_concurrency=int(os.getenv("OCR_MAX_CONCURRENCY", server.get("max_concurrency", 1))),
        instance=inst,
        mindocr_root=_resolve_config_path(config_parent, str(model["mindocr_root"])),
        dict_path=_resolve_config_path(config_parent, str(model["dict_path"])),
        image_tmp_dir=str(model.get("image_tmp_dir", "./runtime/tmp")),
        draw_img_save_dir=str(model.get("draw_img_save_dir", "./runtime/vis")),
        det_algorithm=str(model.get("det_algorithm", "DB_PPOCRv3")),
        rec_algorithm=str(model.get("rec_algorithm", "SVTR_PPOCRv3_CH")),
        rec_image_shape=str(model.get("rec_image_shape", "3,48,320")),
        det_limit_type=str(model.get("det_limit_type", "max")),
        det_limit_side_len=int(model.get("det_limit_side_len", 960)),
        min_confidence=float(model.get("min_confidence", 0.0)),
        det_model_dir=_resolve_optional_dir(config_parent, model.get("det_model_dir")),
        rec_model_dir=_resolve_optional_dir(config_parent, model.get("rec_model_dir")),
        cls_model_dir=_resolve_optional_dir(config_parent, model.get("cls_model_dir")),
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
    for label, p in (
        ("det_model_dir", settings.det_model_dir),
        ("rec_model_dir", settings.rec_model_dir),
        ("cls_model_dir", settings.cls_model_dir),
    ):
        if p is None:
            continue
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {p}")
        if not path.is_dir():
            raise ValueError(f"{label} must be a directory: {p}")
    Path(settings.image_tmp_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.draw_img_save_dir).mkdir(parents=True, exist_ok=True)
