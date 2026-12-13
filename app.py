import os
import io
import base64
import sys
import uuid
import threading
import importlib.util
from collections import OrderedDict
import numpy as np
import cv2
from flask import Flask, render_template, request, flash, url_for, redirect, jsonify
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from xai_engine import DeepfakeXAIEngine
from explainers import XAIComparator, signed_overlay, to_data_url

app = Flask(__name__)
app.secret_key = "super_secret_key"

# One lock for the single shared model: Grad-CAM registers hooks on it, so SHAP/LIME
# batches must never run at the same time as a Grad-CAM pass. Re-entrant on purpose.
MODEL_LOCK = threading.RLock()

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

# SHAP/LIME are imported lazily by explainers.py; report up front if this interpreter lacks them.
MISSING_XAI_PACKAGES = [m for m in ("shap", "lime", "skimage") if importlib.util.find_spec(m) is None]
print(f"Python interpreter: {sys.executable}")
if MISSING_XAI_PACKAGES:
    print(f"Warning: {', '.join(MISSING_XAI_PACKAGES)} not installed for this interpreter; "
          f"SHAP/LIME comparison will fail. Start the app with the project's .venv Python.")

# Comparison service (CBM vs SHAP vs LIME) reusing the SAME model object, processor and device.
comparator = XAIComparator(model, processor, device, xai_engine, MODEL_LOCK) if model is not None else None

# Small in-memory cache of uploaded images for the comparison page (no files written to disk).
IMAGE_CACHE = OrderedDict()
IMAGE_CACHE_LOCK = threading.Lock()
IMAGE_CACHE_SIZE = 16
BUDGETS = {"fast": 300, "standard": 500, "detailed": 1000}


def cache_image(image):
    image_id = uuid.uuid4().hex
    with IMAGE_CACHE_LOCK:
        IMAGE_CACHE[image_id] = {"image": image, "baseline": None, "maps": {}}
        while len(IMAGE_CACHE) > IMAGE_CACHE_SIZE:
            IMAGE_CACHE.popitem(last=False)
    return image_id


def get_cached(image_id):
    with IMAGE_CACHE_LOCK:
        entry = IMAGE_CACHE.get(image_id or "")
        if entry is not None:
            IMAGE_CACHE.move_to_end(image_id)
        return entry


def image_to_data_url(image, max_side=None):
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side))
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode('utf-8')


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
        with MODEL_LOCK:
            xai_result = xai_engine.explain(image, model, processor, device=device)
        compare_id = cache_image(image)
        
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
            cf_confidence=xai_result["cf_confidence"],
            cbm_fake_prob=xai_result["cbm_fake_prob"],
            cbm_concepts=xai_result["cbm_concepts"],
            compare_id=compare_id
        )
        
    except Exception as e:
        flash(f'Error processing image: {str(e)}', 'error')
        return render_template('intro.html')

@app.route('/intervene', methods=['POST'])
def intervene():
    """
    Human Intervention Studio: runs the trained CBM's task head on the five submitted
    bottleneck values. The detector is not involved.
    """
    try:
        data = request.get_json(force=True)
        concept_values = data.get("concepts", {})
        result = xai_engine.intervene(concept_values)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ----------------------------------------------------------------------
# XAI comparison: CBM (existing) vs SHAP vs LIME on the same model & input
# ----------------------------------------------------------------------
@app.route('/compare', methods=['GET', 'POST'])
def compare():
    if request.method == 'POST':
        file = request.files.get('imgfile')
        if file is None or file.filename == '':
            flash('No selected file', 'error')
            return redirect(url_for('compare'))
        try:
            image = Image.open(io.BytesIO(file.read())).convert('RGB')
        except Exception as e:
            flash(f'Error reading image: {str(e)}', 'error')
            return redirect(url_for('compare'))
        return redirect(url_for('compare', id=cache_image(image)))

    if comparator is None:
        flash('Model is not loaded properly. Cannot run explanations.', 'error')
    image_id = request.args.get('id')
    entry = get_cached(image_id)
    if image_id and entry is None:
        flash('That image is no longer cached. Please upload it again.', 'error')
    return render_template(
        'compare.html',
        image_id=image_id if entry else None,
        orig_data_url=image_to_data_url(entry["image"], max_side=1024) if entry else None,
        budgets=BUDGETS,
    )


def _baseline(entry):
    if entry["baseline"] is None:
        entry["baseline"] = comparator.baseline(entry["image"])
    return entry["baseline"]


def _display_base(image):
    """Original image, capped at 512 px, used as the backdrop for SHAP/LIME overlays."""
    disp = image.copy()
    disp.thumbnail((512, 512))
    return np.asarray(disp)


@app.route('/api/explain/<method>', methods=['POST'])
def api_explain(method):
    if comparator is None:
        return jsonify({"success": False, "error": "Model is not loaded"}), 503
    if method not in ("cbm", "shap", "lime"):
        return jsonify({"success": False, "error": f"Unknown method '{method}'"}), 404
    data = request.get_json(silent=True) or {}
    entry = get_cached(data.get("id"))
    if entry is None:
        return jsonify({"success": False, "error": "Image not found in cache; upload it again"}), 404
    budget = BUDGETS.get(data.get("budget", "standard"), BUDGETS["standard"])

    try:
        base = _baseline(entry)
        out = {
            "success": True,
            "method": method,
            "model_verdict": base["verdict"],
            "model_fake_prob": round(base["fake_prob"] * 100.0, 4),
            "model_fake_log_odds": round(base["fake_log_odds"], 4),
        }
        if method == "cbm":
            r = comparator.run_cbm(entry["image"], device)
            entry["maps"]["cbm"] = r["map"]
            out.update({
                "heatmap": r["heatmaps"]["global"],
                "explained_fake_prob": r["fake_prob"],
                "runtime_s": round(r["runtime_s"], 2),
                "concepts": [{"name": c["name"], "status": c["status"], "score": c["score"],
                              "available": c["available"]} for c in r["concepts"].values()],
                "spatial_leakage": r["spatial_leakage"],
                "bottleneck_faithfulness": r["bottleneck_faithfulness"],
                "cbm_verdict": r["cf_verdict"],
                "cbm_fake_prob": r["cbm_fake_prob"],
            })
        else:
            disp = _display_base(entry["image"])
            h, w = disp.shape[:2]
            if method == "shap":
                r = comparator.run_shap(base["image224"], max_evals=budget)
                m = cv2.resize(r["map"], (w, h), interpolation=cv2.INTER_CUBIC)
                overlay = signed_overlay(disp, m)
                out.update({
                    "base_value": round(r["base_value"], 4),
                    "additivity_error": round(r["additivity_error"], 6),
                    "evaluations": r["max_evals"],
                })
            else:
                r = comparator.run_lime(base["image224"], num_samples=budget)
                m = cv2.resize(r["map"], (w, h), interpolation=cv2.INTER_NEAREST)
                bnd = cv2.resize(r["boundaries"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                overlay = signed_overlay(disp, m, boundaries=bnd)
                out.update({
                    "n_segments": r["n_segments"],
                    "fit_r2": round(r["fit_r2"], 4),
                    "intercept": round(r["intercept"], 4),
                    "evaluations": r["num_samples"],
                })
            entry["maps"][method] = r["map"]
            out.update({
                "heatmap": to_data_url(overlay),
                "explained_fake_prob": round(float(1.0 / (1.0 + np.exp(-r["output"]))) * 100.0, 4),
                "explained_fake_log_odds": round(r["output"], 4),
                "runtime_s": round(r["runtime_s"], 2),
            })
        return jsonify(out)
    except ModuleNotFoundError as e:
        # Almost always: the server was started with a Python that is not the project's .venv
        return jsonify({"success": False, "error": (
            f"{e}. This server is running on {sys.executable}, which does not have it installed. "
            f"Start the app with the project's .venv Python.")}), 500
    except Exception as e:
        app.logger.exception("Explanation '%s' failed", method)
        return jsonify({"success": False, "error": f"{type(e).__name__}: {e}"}), 500


@app.route('/api/agreement', methods=['POST'])
def api_agreement():
    data = request.get_json(silent=True) or {}
    entry = get_cached(data.get("id"))
    if entry is None:
        return jsonify({"success": False, "error": "Image not found in cache"}), 404
    maps = {k: entry["maps"][k] for k in ("cbm", "shap", "lime") if k in entry["maps"]}
    if len(maps) < 2:
        return jsonify({"success": False, "error": "Run at least two methods first"}), 400
    face = comparator.face_mask(xai_engine, entry["image"])
    return jsonify({"success": True, **comparator.agreement(maps, face)})


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5001))
    print(f"Starting DeepGuard XAI server on http://127.0.0.1:{port}")
    app.run(debug=True, port=port)
