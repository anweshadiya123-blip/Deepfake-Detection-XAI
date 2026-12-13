"""
test_app_e2e.py - Automated End-to-End Verification for Explainable AI in Deepfake Detection
"""

import io
import os
import pytest
from PIL import Image
import app as app_module
from app import app

FAKE_IMG = "Dataset/Validation/Fake/fake_0.jpg"
REAL_IMG = "Dataset/Validation/Real/real_0.jpg"


def test_routes_and_xai():
    """Detector, dashboard and heatmaps. Must pass whether or not the CBM has been trained."""
    print("\n--- 1. Testing GET / ---")
    client = app.test_client()
    resp = client.get('/')
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    assert b"DeepGuard" in resp.data
    print("GET / passed successfully.")

    print("\n--- 2. Testing POST /predict with Fake Image ---")
    fake_img_path = FAKE_IMG
    assert os.path.exists(fake_img_path), f"Fake image missing at {fake_img_path}"
    
    with open(fake_img_path, "rb") as f:
        img_bytes = f.read()

    data = {
        'imgfile': (io.BytesIO(img_bytes), 'fake_test.jpg')
    }
    resp = client.post('/predict', data=data, content_type='multipart/form-data')
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    html = resp.data.decode('utf-8')
    
    # Check XAI components in response
    assert "Explainable Forensic Report" in html, "Missing XAI Forensic Report"
    assert "Concept Bottleneck Layer" in html, "Missing Concept Bottleneck Layer"
    assert "Locality Heatmap Viewer" in html, "Missing Locality Heatmap Viewer"
    assert "Concept Leakage &amp; Locality Purity" in html or "Concept Leakage" in html, "Missing Concept Leakage section"
    assert "Human Intervention Studio" in html, "Missing Human Intervention Studio"
    assert "Facial Boundary &amp; Blending Seams" in html or "Facial Boundary" in html
    assert "Orbital &amp; Ocular Inconsistencies" in html or "Orbital" in html
    assert "Perioral &amp; Dental Irregularities" in html or "Perioral" in html
    assert "Dermal Texture &amp; Frequency Smoothing" in html or "Dermal" in html
    assert "Illumination &amp; Chromatic Incoherence" in html or "Illumination" in html
    print("POST /predict with fake image passed successfully! All XAI components verified.")

    print("\n--- 4. Testing POST /predict with Real Image ---")
    real_img_path = REAL_IMG
    assert os.path.exists(real_img_path), f"Real image missing at {real_img_path}"
    
    with open(real_img_path, "rb") as f:
        real_bytes = f.read()

    data_real = {
        'imgfile': (io.BytesIO(real_bytes), 'real_test.jpg')
    }
    resp_real = client.post('/predict', data=data_real, content_type='multipart/form-data')
    assert resp_real.status_code == 200
    html_real = resp_real.data.decode('utf-8')
    assert "REAL" in html_real
    print("POST /predict with real image passed successfully!")

    print("\nDetector routes verified end-to-end.")


@pytest.mark.skipif(app_module.xai_engine.cbm is None,
                    reason="trained CBM not found (run build_cbm_dataset.py, then train_cbm.py)")
def test_cbm_intervention():
    client = app.test_client()
    fake_img_path = FAKE_IMG
    with open(fake_img_path, "rb") as f:
        resp = client.post('/predict', data={'imgfile': (io.BytesIO(f.read()), 'fake_test.jpg')},
                           content_type='multipart/form-data')
    html = resp.data.decode('utf-8')

    print("\n--- 3. Testing POST /intervene (trained CBM task head) ---")
    # Baseline: the CBM's own predicted bottleneck values and output for this image
    base = app_module.xai_engine.explain(Image.open(fake_img_path).convert("RGB"), app_module.model,
                                         app_module.processor, device=app_module.device)
    assert set(base["cbm_concepts"]) == {"boundary", "eyes", "mouth", "skin", "lighting"}
    assert "Automatically measured target" in html or "Measured target unavailable" in html

    # Sending the unedited bottleneck values reproduces the baseline CBM output exactly (Reset)
    resp_base = client.post('/intervene', json={"concepts": base["cbm_concepts"]})
    assert resp_base.status_code == 200
    rb = resp_base.get_json()
    assert rb["success"] is True
    assert rb["verdict"] == base["cf_verdict"] and rb["confidence"] == base["cf_confidence"]

    # Editing concepts changes the CBM output (its task head reads only the bottleneck).
    # The direction is learned from data, so only the change itself is asserted.
    low = client.post('/intervene', json={"concepts": {c: 5.0 for c in base["cbm_concepts"]}}).get_json()
    high = client.post('/intervene', json={"concepts": {c: 95.0 for c in base["cbm_concepts"]}}).get_json()
    assert low["success"] and high["success"]
    print(f"CBM with all concepts at 5: {low['verdict']} (P(FAKE) {low['fake_prob']}%); "
          f"at 95: {high['verdict']} (P(FAKE) {high['fake_prob']}%)")
    assert low["fake_prob"] != high["fake_prob"], "CBM output must depend on the bottleneck values"

    # All five concepts are required
    assert client.post('/intervene', json={"concepts": {"eyes": 50.0}}).status_code == 400



if __name__ == "__main__":
    test_routes_and_xai()
    if app_module.xai_engine.cbm is not None:
        test_cbm_intervention()
