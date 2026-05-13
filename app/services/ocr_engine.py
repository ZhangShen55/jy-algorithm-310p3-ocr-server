from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from argparse import Namespace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import Settings
from app.utils.image import decode_base64_image


class MindOCREngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._text_system = None
        self._init_mindocr()

    def _init_mindocr(self) -> None:
        s = self.settings
        mindocr_root = Path(s.mindocr_root).resolve()
        infer_text_dir = mindocr_root / "tools" / "infer" / "text"
        utils_dir = infer_text_dir / "utils"

        # 关键：MindOCR 的 utils 必须排在 Ascend te/utils 前面。
        for p in [str(utils_dir), str(infer_text_dir), str(mindocr_root)]:
            if p not in sys.path:
                sys.path.insert(0, p)

        os.environ.setdefault("DEVICE_ID", str(s.instance.device_id))
        os.environ.setdefault("ASCEND_DEVICE_ID", str(s.instance.device_id))

        import mindspore as ms

        ms.set_context(device_target="Ascend", device_id=s.instance.device_id)

        from predict_system import TextSystem  # type: ignore

        self._text_system = TextSystem(self._build_args())

    def _build_args(self) -> Namespace:
        s = self.settings
        return Namespace(
            mode="system",
            image_dir="",
            det_algorithm=s.det_algorithm,
            det_amp_level="O0",
            det_model_dir=s.det_model_dir,
            det_limit_side_len=s.det_limit_side_len,
            det_limit_type=s.det_limit_type,
            det_box_type="quad",
            det_db_thresh=0.3,
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=1.5,
            det_db_score_mode="fast",
            rec_algorithm=s.rec_algorithm,
            rec_amp_level="O0",
            rec_model_dir=s.rec_model_dir,
            rec_image_shape=s.rec_image_shape,
            rec_batch_mode=True,
            rec_batch_num=8,
            rec_char_dict_path=s.dict_path,
            draw_img_save_dir=s.draw_img_save_dir,
            visualize_output=False,
            save_crop_res=False,
            crop_res_save_dir="./runtime/crops",
            ser_model_dir=None,
            ser_class_dict_path=None,
            table_model_dir=None,
            table_char_dict_path=None,
            layout_model_dir=None,
            layout_category_dict_path=None,
            cls_algorithm="M3",
            cls_model_dir=s.cls_model_dir,
            use_angle_cls=False,
            cls_batch_num=8,
            cls_thresh=0.9,
            cls_image_shape="3,48,192",
            cls_amp_level="O0",
            save_cls_result=False,
            cls_result_save_dir="./runtime/cls",
            drop_score=0.0,
            save_log_path="./runtime/logs",
            vis_font_path=None,
            warmup=False,
        )

    def predict_base64(self, image_b64: str) -> list[dict[str, Any]]:
        image = decode_base64_image(image_b64)
        return self.predict_image(image)

    def predict_image(self, image: np.ndarray) -> list[dict[str, Any]]:
        if self._text_system is None:
            raise RuntimeError("OCR engine is not initialized")

        tmp_dir = Path(self.settings.image_tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="ocr_", suffix=".jpg", dir=str(tmp_dir))
        os.close(fd)

        try:
            if not cv2.imwrite(tmp_path, image):
                raise RuntimeError("failed to write temp image")

            # 单模型实例默认串行，避免 MindSpore 图执行对象并发不安全。
            with self._lock:
                outputs = self._text_system(tmp_path, do_visualize=False)

            return self._normalize(outputs)
        finally:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass

    def _normalize(self, outputs: Any) -> list[dict[str, Any]]:
        if not isinstance(outputs, (tuple, list)) or len(outputs) < 2:
            raise RuntimeError(f"unexpected OCR output: {type(outputs)}")

        boxes = self._to_boxes(outputs[0])
        text_scores = self._to_text_scores(outputs[1])

        results: list[dict[str, Any]] = []
        for box, (text, score) in zip(boxes, text_scores):
            if not text.strip():
                continue
            if score < self.settings.min_confidence:
                continue
            results.append(
                {
                    "text": text,
                    "confidence": float(score),
                    "text_region": box,
                }
            )
        return results

    @staticmethod
    def _to_boxes(boxes: Any) -> list[list[list[int]]]:
        if hasattr(boxes, "tolist"):
            boxes = boxes.tolist()

        ret = []
        for box in boxes or []:
            pts = [[int(round(float(p[0]))), int(round(float(p[1])))] for p in box]
            ret.append(pts)
        return ret

    @staticmethod
    def _to_text_scores(text_scores: Any) -> list[tuple[str, float]]:
        if hasattr(text_scores, "tolist"):
            text_scores = text_scores.tolist()

        ret = []
        for item in text_scores or []:
            if isinstance(item, dict):
                text = item.get("text") or item.get("transcription") or ""
                score = item.get("confidence") or item.get("score") or 0.0
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                text, score = item[0], item[1]
            else:
                text, score = str(item), 0.0
            ret.append((str(text), float(score)))
        return ret


def result_to_json_string(results: list[dict[str, Any]]) -> str:
    return json.dumps(results, ensure_ascii=False, separators=(",", ":"))
