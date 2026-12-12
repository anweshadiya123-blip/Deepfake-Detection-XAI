"""
test_app_e2e.py - Automated End-to-End Verification for Explainable AI in Deepfake Detection
"""

import io
import os
import pytest
from PIL import Image
from app import app

def test_routes_and_xai():
    print("\n--- 1. Testing GET / ---")
    client = app.test_client()
    resp = client.get('/')
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    assert b"DeepGuard" in resp.data
    print("GET / passed successfully.")

    print("\n--- 2. Testing POST /predict with Fake Image ---")
    fake_img_path = "Dataset/Validation/Fake/fake_0.jpg"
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

    print("\n--- 3. Testing POST /intervene (Counterfactual Intervention API) ---")
    # Simulate intervening to reduce all artifact indicators to low (authentic) levels
    intervention_payload = {
        "concepts": {
            "boundary": 10.0,
            "eyes": 12.0,
            "mouth": 15.0,
            "skin": 10.0,
            "lighting": 10.0
        }
    }
    resp_intervene = client.post('/intervene', json=intervention_payload)
    assert resp_intervene.status_code == 200
    res_json = resp_intervene.get_json()
    assert res_json["success"] is True
    print(f"Counterfactual result with low artifact values: {res_json['verdict']} ({res_json['confidence']}%)")
    assert res_json["verdict"] == "REAL", "Should flip to REAL when artifacts are intervened down!"

    # Simulate intervening to raise artifact indicators to high levels
    high_artifact_payload = {
        "concepts": {
            "boundary": 90.0,
            "eyes": 85.0,
            "mouth": 80.0,
            "skin": 75.0,
            "lighting": 70.0
        }
    }
    resp_intervene_high = client.post('/intervene', json=high_artifact_payload)
    assert resp_intervene_high.status_code == 200
    res_high = resp_intervene_high.get_json()
    assert res_high["success"] is True
    print(f"Counterfactual result with high artifact values: {res_high['verdict']} ({res_high['confidence']}%)")
    assert res_high["verdict"] == "FAKE", "Should flip to FAKE when artifacts are intervened up!"

    print("\n--- 4. Testing POST /predict with Real Image ---")
    real_img_path = "Dataset/Validation/Real/real_0.jpg"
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

    print("\nALL TESTS PASSED! Explainable AI system verified end-to-end.")

if __name__ == "__main__":
    test_routes_and_xai()
