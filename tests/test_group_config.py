from pathlib import Path

from app.core.config import load_group_settings


def test_load_group_settings_reads_workers(tmp_path, monkeypatch):
    mindocr_root = tmp_path / "mindocr"
    dict_path = mindocr_root / "mindocr" / "utils" / "dict" / "ch_dict.txt"
    dict_path.parent.mkdir(parents=True)
    dict_path.write_text("x\n", encoding="utf-8")

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
[server]
host = "0.0.0.0"
port = 8866
log_level = "info"
max_concurrency = 10
default_instance = "npu0"
default_group = "npu0"

[model]
mindocr_root = "{mindocr_root}"
dict_path = "{dict_path}"

[[instances]]
name = "npu0"
device_id = 0
port = 8866

[[groups]]
name = "npu0"
host = "0.0.0.0"
port = 8866

[[groups.workers]]
name = "npu0_w0"
device_id = 0
port = 8868

[[groups.workers]]
name = "npu0_w1"
device_id = 0
port = 8869
""",
        encoding="utf-8",
    )

    monkeypatch.delenv("OCR_GROUP", raising=False)
    settings = load_group_settings(str(config_path))

    assert settings.name == "npu0"
    assert settings.port == 8866
    assert [worker.name for worker in settings.workers] == ["npu0_w0", "npu0_w1"]
    assert [worker.device_id for worker in settings.workers] == [0, 0]
    assert [worker.url for worker in settings.workers] == [
        "http://127.0.0.1:8868",
        "http://127.0.0.1:8869",
    ]
