"""License plate detection using a second YOLO model."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


DEFAULT_PLATE_MODEL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"


@dataclass
class PlateDetection:
    confidence: float
    box: list[float]


class PlateDetector:
    """Runs a compact plate detector on cropped vehicle images."""

    def __init__(self, model_path: str | None = None, conf: float = 0.25, imgsz: int = 320):
        # Set ANPR_PLATE_MODEL=/path/to/best.pt to use your own Indian plate detector.
        self.model_path = model_path or os.getenv("ANPR_PLATE_MODEL", DEFAULT_PLATE_MODEL)
        self.model = YOLO(self.model_path)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, vehicle_crop: np.ndarray) -> list[PlateDetection]:
        if vehicle_crop.size == 0:
            return []

        results = self.model.predict(vehicle_crop, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        plates: list[PlateDetection] = []

        for box in results.boxes:
            plates.append(
                PlateDetection(
                    confidence=float(box.conf.item()),
                    box=box.xyxy[0].cpu().numpy().astype(float).tolist(),
                )
            )
        return plates
