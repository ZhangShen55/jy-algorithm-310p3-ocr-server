from __future__ import annotations

import os
from pathlib import Path

# app/core/ascend_runtime.py -> 仓库根目录
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def ensure_ascend_runtime_env() -> None:
    """
    将昇腾 / MindSpore 算子编译落盘目录从「当前工作目录」挪到 runtime/ 下，避免根目录 kernel_meta 膨胀。

    - ASCEND_WORK_PATH：CANN 侧常见为 ${ASCEND_WORK_PATH}/kernel_meta/...
    - MS_COMPILER_CACHE_PATH：MindSpore Ascend 编译缓存（rank_*/kernel_meta 等）

    使用 setdefault，便于部署时用环境变量覆盖。
    """
    ascend = _REPO_ROOT / "runtime" / "ascend_work"
    ms_cache = _REPO_ROOT / "runtime" / "ms_compiler_cache"
    ascend.mkdir(parents=True, exist_ok=True)
    ms_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ASCEND_WORK_PATH", str(ascend))
    os.environ.setdefault("MS_COMPILER_CACHE_PATH", str(ms_cache))
