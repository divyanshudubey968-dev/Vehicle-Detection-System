"""Utility helpers for the ANPR pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


INDIAN_PLATE_PATTERN = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}")
DIGIT_FIXES = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"})
LETTER_FIXES = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "7": "T"})


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from disk and fail with a clear error if it cannot load."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def resize_for_inference(image: np.ndarray, size: int = 640) -> np.ndarray:
    """Resize while preserving aspect ratio so YOLO inference stays fast."""
    h, w = image.shape[:2]
    scale = min(size / max(h, w), 1.0)
    if scale == 1.0:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def crop_image(image: np.ndarray, box: Iterable[float], pad: int = 4) -> np.ndarray:
    """Crop a box from an image with a small optional padding."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return image[y1:y2, x1:x2]


def _normalize_candidate(candidate: str) -> str:
    """Fix OCR confusions using expected Indian plate character positions."""
    if len(candidate) == 10:
        kinds = "LLDDLLDDDD"
    elif len(candidate) == 9:
        kinds = "LLDDLDDDD"
    else:
        return candidate

    fixed: list[str] = []
    for char, kind in zip(candidate, kinds):
        fixed.append(char.translate(LETTER_FIXES if kind == "L" else DIGIT_FIXES))
    return "".join(fixed)


def clean_plate_text(text: str) -> str:
    """Clean OCR text and return the best Indian-format plate candidate."""
    compact = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if not compact:
        return ""

    direct = INDIAN_PLATE_PATTERN.search(compact)
    if direct:
        return direct.group(0)

    # Indian private/commercial plates are commonly 9 or 10 chars:
    # AA00A0000 or AA00AA0000. OCR often swaps similar letters/digits.
    for size in (10, 9):
        for start in range(0, max(1, len(compact) - size + 1)):
            normalized = _normalize_candidate(compact[start : start + size])
            match = INDIAN_PLATE_PATTERN.fullmatch(normalized)
            if match:
                return match.group(0)

    return compact


def draw_box(
    image: np.ndarray,
    box: Iterable[float],
    label: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw one labeled bounding box in-place."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def save_json(data: list[dict], output_path: str | Path) -> None:
    """Save pipeline results as pretty JSON."""
    Path(output_path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def create_sample_image(output_path: str | Path = "sample_vehicle.jpg") -> Path:
    """Create a tiny synthetic demo image so beginners can test file I/O."""
    output_path = Path(output_path)
    canvas = np.full((480, 800, 3), (245, 245, 245), dtype=np.uint8)
    cv2.rectangle(canvas, (140, 190), (660, 360), (60, 90, 130), -1)
    cv2.rectangle(canvas, (250, 145), (530, 220), (80, 120, 170), -1)
    cv2.circle(canvas, (250, 365), 42, (25, 25, 25), -1)
    cv2.circle(canvas, (550, 365), 42, (25, 25, 25), -1)
    cv2.rectangle(canvas, (330, 290), (470, 325), (235, 235, 235), -1)
    cv2.putText(canvas, "MH12AB1234", (338, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2)
    cv2.imwrite(str(output_path), canvas)
    return output_path
