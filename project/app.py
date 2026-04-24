"""Streamlit deployment UI for the ANPR pipeline."""

from __future__ import annotations

import json
import tempfile

import cv2
import numpy as np
import streamlit as st

from main import ANPRPipeline


st.set_page_config(page_title="Edge ANPR", layout="wide")
st.title("Edge-Optimized ANPR")


@st.cache_resource
def load_pipeline(plate_model: str | None, gpu_ocr: bool) -> ANPRPipeline:
    """Cache heavy model objects so uploads stay fast after first load."""
    return ANPRPipeline(plate_model=plate_model or None, gpu_ocr=gpu_ocr)


with st.sidebar:
    st.header("Settings")
    plate_model = st.text_input("Plate model path/URL", value="")
    gpu_ocr = st.checkbox("Use GPU for OCR", value=False)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not read the uploaded image.")
    else:
        with st.spinner("Running vehicle detection, plate detection, and OCR..."):
            pipeline = load_pipeline(plate_model, gpu_ocr)
            results, annotated = pipeline.process_image(image)

        left, right = st.columns(2)
        with left:
            st.subheader("Annotated Image")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        with right:
            st.subheader("Extracted Plates")
            if results:
                for item in results:
                    st.success(f"{item['vehicle']}: {item['plate'] or 'No text'}")
            else:
                st.warning("No vehicle/plate found.")

            st.subheader("JSON Output")
            st.json(results)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(results, f, indent=2)
            st.download_button("Download JSON", data=json.dumps(results, indent=2), file_name="anpr_results.json")
else:
    st.info("Upload an image to start.")
