from transformers import AutoModelForImageClassification, AutoImageProcessor

model_name = "prithivMLmods/deepfake-detector-model-v1"

model = AutoModelForImageClassification.from_pretrained(model_name)
processor = AutoImageProcessor.from_pretrained(model_name)
model.save_pretrained("./deepfake_model")
processor.save_pretrained("./deepfake_model")