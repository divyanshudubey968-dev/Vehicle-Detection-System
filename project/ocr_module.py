"""OCR module backed by EasyOCR."""

from __future__ import annotations

import cv2
import easyocr
import numpy as np

from utils import clean_plate_text


class OCRReader:
    """Loads EasyOCR once and extracts cleaned license plate text."""

    def __init__(self, languages: list[str] | None = None, gpu: bool = False):
        self.reader = easyocr.Reader(languages or ["en"], gpu=gpu)

    def _preprocess_variants(self, plate_crop: np.ndarray) -> list[np.ndarray]:
        """Create several OCR-friendly versions of a small plate crop."""
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 75, 75)
        upscaled = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        equalized = cv2.equalizeHist(upscaled)
        adaptive = cv2.adaptiveThreshold(
            equalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            5,
        )
        _, otsu = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return [upscaled, equalized, adaptive, otsu]

    def read_plate(self, plate_crop: np.ndarray) -> tuple[str, float]:
        if plate_crop.size == 0:
            return "", 0.0

        best_text = ""
        best_conf = 0.0
        best_score = -1.0

        for image in self._preprocess_variants(plate_crop):
            results = self.reader.readtext(
                image,
                detail=1,
                paragraph=False,
                decoder="beamsearch",
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            )
            if not results:
                continue

            raw_text = "".join(item[1] for item in results)
            cleaned = clean_plate_text(raw_text)
            avg_conf = sum(float(item[2]) for item in results) / len(results)

            # Prefer valid Indian-format reads, then confidence.
            format_bonus = 1.0 if len(cleaned) in (9, 10) else 0.0
            score = format_bonus + avg_conf
            if score > best_score:
                best_text = cleaned
                best_conf = avg_conf
                best_score = score

        return best_text, best_conf
