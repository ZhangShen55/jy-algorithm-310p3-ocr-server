from __future__ import annotations

import base64

import cv2
import numpy as np


def decode_base64_image(image_b64: str) -> np.ndarray:
    if "," in image_b64 and image_b64.strip().lower().startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]

    try:
        raw = base64.b64decode(image_b64, validate=False)
    except Exception as e:
        raise ValueError("invalid base64 string") from e

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("invalid image data")
    return img
