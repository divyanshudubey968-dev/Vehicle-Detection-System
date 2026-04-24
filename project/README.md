# Edge-Optimized ANPR Pipeline

This project is a complete, modular Automatic Number Plate Recognition system.
It detects vehicles with YOLOv8n, detects license plates with a second YOLO model,
reads plate text with EasyOCR, and returns structured JSON.

## Project Structure

```text
project/
|-- main.py
|-- vehicle_detector.py
|-- plate_detector.py
|-- ocr_module.py
|-- utils.py
|-- app.py
|-- requirements.txt
|-- README.md
```

## Setup

```bash
cd project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Google Colab setup:

```python
!pip install ultralytics easyocr opencv-python streamlit numpy
```

## Plate Model

The vehicle detector uses `yolov8n.pt`, which Ultralytics downloads automatically.
The plate detector defaults to a lightweight YOLOv8 license plate model URL:

```text
https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt
```

For best Indian plate accuracy, train or download an Indian plate detector and pass it:

```bash
python main.py --image car.jpg --plate-model /path/to/best.pt
```

You can also set:

```bash
export ANPR_PLATE_MODEL=/path/to/best.pt
```

## Run the Pipeline

Create a synthetic sample image:

```bash
python main.py --create-sample
```

Run ANPR:

```bash
python main.py --image sample_vehicle.jpg --output-json output.json --output-image annotated.jpg
```

The sample image is only for testing code flow. Real detection quality depends on the YOLO plate model and real vehicle photos.

## Run Streamlit UI

```bash
streamlit run app.py
```

Upload an image, view bounding boxes, extracted plate text, and JSON output.

## Example JSON Output

```json
[
  {
    "vehicle": "car",
    "plate": "MH12AB1234",
    "confidence": 0.92,
    "vehicle_confidence": 0.96,
    "plate_confidence": 0.93,
    "ocr_confidence": 0.92,
    "vehicle_box": [120.5, 80.2, 620.9, 430.1],
    "plate_box": [330.1, 290.4, 470.7, 325.9]
  }
]
```

## Notes for Low Latency

- YOLOv8n is used for lightweight vehicle detection.
- Plate detection runs only on cropped vehicle regions.
- Plate detector image size is smaller (`320`) to reduce latency.
- Models are loaded once and reused in both CLI and Streamlit.
- EasyOCR is cached in the Streamlit app through the full pipeline object.
