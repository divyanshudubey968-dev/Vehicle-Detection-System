"""Command-line entry point for the modular ANPR pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ocr_module import OCRReader
from plate_detector import PlateDetector
from utils import create_sample_image, crop_image, draw_box, read_image, save_json
from vehicle_detector import VehicleDetector


class ANPRPipeline:
    """Vehicle detection -> plate detection -> OCR -> structured JSON."""

    def __init__(self, vehicle_model: str = "yolov8n.pt", plate_model: str | None = None, gpu_ocr: bool = False):
        self.vehicle_detector = VehicleDetector(model_path=vehicle_model)
        self.plate_detector = PlateDetector(model_path=plate_model)
        self.ocr = OCRReader(gpu=gpu_ocr)

    def process_image(self, image) -> tuple[list[dict], object]:
        annotated = image.copy()
        results: list[dict] = []

        vehicles = self.vehicle_detector.detect(image)
        for vehicle in vehicles:
            vehicle_crop = crop_image(image, vehicle.box, pad=8)
            plates = self.plate_detector.detect(vehicle_crop)
            draw_box(annotated, vehicle.box, f"{vehicle.label} {vehicle.confidence:.2f}", (0, 180, 255))

            vx1, vy1, _, _ = [int(v) for v in vehicle.box]
            for plate in plates:
                plate_crop = crop_image(vehicle_crop, plate.box, pad=3)
                text, ocr_conf = self.ocr.read_plate(plate_crop)

                # Convert plate box coordinates from vehicle crop space to full image space.
                px1, py1, px2, py2 = plate.box
                full_plate_box = [px1 + vx1, py1 + vy1, px2 + vx1, py2 + vy1]
                draw_box(annotated, full_plate_box, text or "plate", (0, 255, 0))

                results.append(
                    {
                        "vehicle": vehicle.label,
                        "plate": text,
                        "confidence": round(min(vehicle.confidence, plate.confidence, ocr_conf), 3),
                        "vehicle_confidence": round(vehicle.confidence, 3),
                        "plate_confidence": round(plate.confidence, 3),
                        "ocr_confidence": round(ocr_conf, 3),
                        "vehicle_box": [round(x, 2) for x in vehicle.box],
                        "plate_box": [round(x, 2) for x in full_plate_box],
                    }
                )

        return results, annotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run edge-friendly ANPR on one image.")
    parser.add_argument("--image", type=str, help="Path to an input image.")
    parser.add_argument("--output-json", type=str, default="output.json", help="Where to save JSON results.")
    parser.add_argument("--output-image", type=str, default="annotated.jpg", help="Where to save annotated image.")
    parser.add_argument("--plate-model", type=str, default=None, help="Optional path/URL to YOLO plate weights.")
    parser.add_argument("--create-sample", action="store_true", help="Create sample_vehicle.jpg and exit.")
    parser.add_argument("--gpu-ocr", action="store_true", help="Use GPU for EasyOCR when available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.create_sample:
        sample_path = create_sample_image("sample_vehicle.jpg")
        print(f"Created sample image: {sample_path}")
        return

    if not args.image:
        raise SystemExit("Please pass --image path/to/image.jpg or use --create-sample.")

    image = read_image(args.image)
    pipeline = ANPRPipeline(plate_model=args.plate_model, gpu_ocr=args.gpu_ocr)
    results, annotated = pipeline.process_image(image)

    save_json(results, args.output_json)
    cv2.imwrite(args.output_image, annotated)

    print(f"Saved JSON: {Path(args.output_json).resolve()}")
    print(f"Saved annotated image: {Path(args.output_image).resolve()}")
    print(results)


if __name__ == "__main__":
    main()
