import os

from app.core.ascend_runtime import ensure_ascend_runtime_env


def test_ensure_ascend_runtime_env_sets_defaults(monkeypatch):
    monkeypatch.delenv("ASCEND_WORK_PATH", raising=False)
    monkeypatch.delenv("MS_COMPILER_CACHE_PATH", raising=False)
    ensure_ascend_runtime_env()
    assert "runtime" in os.environ["ASCEND_WORK_PATH"]
    assert os.environ["ASCEND_WORK_PATH"].endswith(os.path.join("runtime", "ascend_work"))
    assert os.environ["MS_COMPILER_CACHE_PATH"].endswith(os.path.join("runtime", "ms_compiler_cache"))
    assert os.path.isdir(os.environ["ASCEND_WORK_PATH"])
    assert os.path.isdir(os.environ["MS_COMPILER_CACHE_PATH"])
