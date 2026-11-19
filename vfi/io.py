"""Explicit RGB float32 image I/O and strict JSON serialization."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


def validate_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected an H×W×3 RGB numpy array.")
    if frame.dtype != np.float32:
        raise ValueError("Frames must be float32 in [0, 1].")
    if min(frame.shape[:2]) < 8:
        raise ValueError("Frames must be at least 8×8 pixels.")
    if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
        raise ValueError("Frames must contain finite values in [0, 1].")


def validate_pair(frame0, frame1):
    validate_frame(frame0)
    validate_frame(frame1)
    if frame0.shape != frame1.shape:
        raise ValueError("Input frames must have the same shape.")


def read_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def to_uint8(frame):
    return np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8)


def write_image(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(to_uint8(frame), cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write image: {path}")


def json_safe(value):
    """JSON has no numeric infinity; preserve it as a labelled string."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
