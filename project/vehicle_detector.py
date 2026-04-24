"""Vehicle detection using lightweight YOLOv8n."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
}


@dataclass
class Detection:
    label: str
    confidence: float
    box: list[float]


class VehicleDetector:
    """Loads YOLOv8n once and returns only vehicle detections."""

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.35, imgsz: int = 640):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        detections: list[Detection] = []

        for box in results.boxes:
            cls_id = int(box.cls.item())
            if cls_id not in VEHICLE_CLASS_IDS:
                continue
            detections.append(
                Detection(
                    label=VEHICLE_CLASS_IDS[cls_id],
                    confidence=float(box.conf.item()),
                    box=box.xyxy[0].cpu().numpy().astype(float).tolist(),
                )
            )
        return detections
