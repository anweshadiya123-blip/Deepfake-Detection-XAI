import os
import hashlib
import urllib.request
from transformers import AutoModelForImageClassification, AutoImageProcessor

model_name = "prithivMLmods/deepfake-detector-model-v1"

model = AutoModelForImageClassification.from_pretrained(model_name)
processor = AutoImageProcessor.from_pretrained(model_name)
model.save_pretrained("./deepfake_model")
processor.save_pretrained("./deepfake_model")

# YuNet face detector (OpenCV Zoo) used by forensic_features.py to locate facial landmarks
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_PATH = os.path.join("models", "face_detection_yunet_2023mar.onnx")

if not os.path.exists(YUNET_PATH):
    os.makedirs("models", exist_ok=True)
    data = urllib.request.urlopen(YUNET_URL).read()
    if hashlib.sha256(data).hexdigest() != YUNET_SHA256:
        raise RuntimeError("YuNet download failed its checksum; not saving it.")
    with open(YUNET_PATH, "wb") as f:
        f.write(data)
    print(f"Saved {YUNET_PATH}")
