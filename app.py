import os
import io
import base64
from flask import Flask, render_template, request, flash, url_for, redirect, jsonify
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from xai_engine import DeepfakeXAIEngine

app = Flask(__name__)
app.secret_key = "super_secret_key"

# 1. Setup Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. Initialize XAI Engine
xai_engine = DeepfakeXAIEngine()

# 3. Load the Model
print("Loading model and XAI components...")
model = None
processor = None
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "deepfake_model")
checkpoint_path = os.path.join(BASE_DIR, "best_checkpoint.pt")

try:
    processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForImageClassification.from_pretrained(MODEL_DIR)
    
    # Load weights onto CPU first to avoid peak GPU VRAM allocation spikes
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        del checkpoint

    try:
        model.to(device)
    except Exception as dev_err:
        print(f"Warning: GPU allocation failed ({dev_err}), falling back to CPU...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        device = torch.device('cpu')
        model.to(device)

    model.eval()
    print(f"Model and weights loaded successfully on {device}!")
except Exception as e:
    print(f"Error loading model: {e}")
    import traceback
    traceback.print_exc()
    model = None

# 4. Define Routes
@app.route('/')
def home():
    return render_template('intro.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or processor is None:
        flash('Model is not loaded properly. Cannot run inference.', 'error')
        return render_template('intro.html')

    if 'imgfile' not in request.files:
        flash('No file uploaded', 'error')
        return render_template('intro.html')
        
    file = request.files['imgfile']
    if file.filename == '':
        flash('No selected file', 'error')
        return render_template('intro.html')

    try:
        # Read the image
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Save base64 representation of original image
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=95)
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        orig_data_url = f"data:image/jpeg;base64,{img_base64}"
        
        # Run Explainable AI pipeline
        xai_result = xai_engine.explain(image, model, processor, device=device)
        
        return render_template(
            'intro.html',
            prediction=xai_result["verdict"],
            confidence=xai_result["confidence"],
            fake_prob=xai_result["fake_prob"],
            real_prob=xai_result["real_prob"],
            uploaded_image=img_base64,
            orig_data_url=orig_data_url,
            concepts=xai_result["concepts"],
            heatmaps=xai_result["heatmaps"],
            spatial_leakage=xai_result["spatial_leakage"],
            locality_faithfulness=xai_result["locality_faithfulness"],
            leakage_assessment=xai_result["leakage_assessment"],
            leakage_color=xai_result["leakage_color"],
            leakage_details=xai_result["leakage_details"],
            bottleneck_faithfulness=xai_result["bottleneck_faithfulness"],
            bottleneck_color=xai_result["bottleneck_color"],
            concept_threshold=xai_result["concept_threshold"],
            face_found=xai_result["face_found"],
            cf_verdict=xai_result["cf_verdict"],
            cf_confidence=xai_result["cf_confidence"]
        )
        
    except Exception as e:
        flash(f'Error processing image: {str(e)}', 'error')
        return render_template('intro.html')

@app.route('/intervene', methods=['POST'])
def intervene():
    """
    Endpoint for real-time concept slider adjustments (Human-in-the-loop Counterfactual Analysis).
    """
    try:
        data = request.get_json(force=True)
        concept_values = data.get("concepts", {})
        result = xai_engine.intervene(concept_values)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting DeepGuard XAI server on http://127.0.0.1:{port}")
    app.run(debug=True, port=port)
