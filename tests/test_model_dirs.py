from pathlib import Path

import pytest

from app.core.config import load_settings


def test_model_dirs_resolve_relative_to_config_parent(tmp_path, monkeypatch):
    mindocr_root = tmp_path / "mindocr"
    dict_path = mindocr_root / "dict.txt"
    dict_path.parent.mkdir(parents=True)
    dict_path.write_text("x\n", encoding="utf-8")

    det_dir = tmp_path / "app" / "models" / "det"
    det_dir.mkdir(parents=True)

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
[server]
host = "0.0.0.0"
port = 8866
log_level = "info"
max_concurrency = 1
default_instance = "npu0"

[model]
mindocr_root = "{mindocr_root}"
dict_path = "{dict_path}"
det_model_dir = "./app/models/det"

[[instances]]
name = "npu0"
device_id = 0
port = 8866
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("OCR_INSTANCE", "npu0")
    settings = load_settings(str(config_path))

    assert settings.det_model_dir == str(det_dir.resolve())
    assert settings.rec_model_dir is None
    assert settings.cls_model_dir is None


def test_model_dir_missing_raises(tmp_path, monkeypatch):
    mindocr_root = tmp_path / "mindocr"
    dict_path = mindocr_root / "dict.txt"
    dict_path.parent.mkdir(parents=True)
    dict_path.write_text("x\n", encoding="utf-8")

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
[server]
host = "0.0.0.0"
port = 8866
log_level = "info"
max_concurrency = 1
default_instance = "npu0"

[model]
mindocr_root = "{mindocr_root}"
dict_path = "{dict_path}"
det_model_dir = "./app/models/missing"

[[instances]]
name = "npu0"
device_id = 0
port = 8866
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("OCR_INSTANCE", "npu0")
    with pytest.raises(FileNotFoundError) as exc_info:
        load_settings(str(config_path))
    assert "det_model_dir" in str(exc_info.value)
