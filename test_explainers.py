"""
test_explainers.py - Tests for the SHAP / LIME integration and the comparison page.

Each explanation method is tested on its own first, then the comparison interface.
Uses images from Dataset/Test (not committed). Run:  pytest -q test_explainers.py
"""

import io
import os
import numpy as np
import pytest
from PIL import Image

import app as app_module
from explainers import FAKE_CLASS

REAL_IMG = "Dataset/Test/Real/real_5.jpg"
FAKE_IMG = "Dataset/Test/Fake/fake_5.jpg"

pytestmark = pytest.mark.skipif(
    app_module.comparator is None or not os.path.exists(REAL_IMG),
    reason="model or test images not available",
)


@pytest.fixture(scope="module")
def comparator():
    return app_module.comparator


@pytest.fixture(scope="module")
def fake_case(comparator):
    image = Image.open(FAKE_IMG).convert("RGB")
    return image, comparator.baseline(image)


# ----------------------------------------------------------------------
# Same model, same input
# ----------------------------------------------------------------------
def test_single_shared_model(comparator):
    """SHAP/LIME use the exact model object the app loaded (no second copy)."""
    assert comparator.predictor.model is app_module.model
    assert comparator.predictor.processor is app_module.processor
    assert comparator.engine is app_module.xai_engine


def test_reconstructed_input_matches_model_input(fake_case):
    """The 224x224 image SHAP/LIME perturb reproduces the model's own input."""
    _, base = fake_case
    assert base["image224"].shape == (224, 224, 3)
    assert base["reconstruction_log_odds_diff"] < 1e-2


# ----------------------------------------------------------------------
# Each method independently
# ----------------------------------------------------------------------
def test_cbm_unchanged_and_consistent(comparator, fake_case):
    image, base = fake_case
    r = comparator.run_cbm(image, app_module.device)
    assert r["verdict"] == base["verdict"]
    assert abs(r["fake_prob"] - base["fake_prob"] * 100) < 0.01  # explain() reports percent, rounded to 2 dp
    assert r["map"].shape == (14, 14) and r["map"].min() >= 0


def test_shap(comparator, fake_case):
    _, base = fake_case
    r = comparator.run_shap(base["image224"], max_evals=300)
    assert r["map"].shape == (224, 224)
    assert abs(r["output"] - base["fake_log_odds"]) < 1e-2          # explains the same prediction
    assert r["additivity_error"] < 1e-3                                # SHAP efficiency property
    assert np.abs(r["map"]).sum() > 0


def test_lime(comparator, fake_case):
    _, base = fake_case
    r1 = comparator.run_lime(base["image224"], num_samples=300)
    r2 = comparator.run_lime(base["image224"], num_samples=300)
    assert r1["map"].shape == (224, 224)
    assert abs(r1["output"] - base["fake_log_odds"]) < 1e-2          # explains the same prediction
    assert r1["n_segments"] > 10
    assert np.allclose(r1["map"], r2["map"])                         # seeded -> reproducible
    assert np.abs(r1["map"]).sum() > 0


def test_fake_class_index():
    assert app_module.model.config.id2label[FAKE_CLASS].lower() == "fake"


# ----------------------------------------------------------------------
# Comparison interface
# ----------------------------------------------------------------------
def test_comparison_interface():
    client = app_module.app.test_client()

    assert client.get('/compare').status_code == 200

    with open(REAL_IMG, "rb") as f:
        resp = client.post('/compare', data={'imgfile': (io.BytesIO(f.read()), 'real.jpg')},
                           content_type='multipart/form-data')
    assert resp.status_code == 302
    location = resp.headers["Location"]
    image_id = location.split("id=")[1]

    page = client.get(location)
    assert page.status_code == 200
    html = page.data.decode()
    assert 'id="card-cbm"' in html and 'id="card-shap"' in html and 'id="card-lime"' in html

    results = {}
    for method in ("cbm", "shap", "lime"):
        r = client.post(f'/api/explain/{method}', json={"id": image_id, "budget": "fast"})
        assert r.status_code == 200, r.data
        d = r.get_json()
        assert d["success"] and d["heatmap"].startswith("data:image/jpeg;base64,")
        results[method] = d

    # All three report the same model prediction and explain that same output
    probs = {m: d["model_fake_prob"] for m, d in results.items()}
    assert len(set(probs.values())) == 1
    for m, d in results.items():
        assert abs(d["explained_fake_prob"] - d["model_fake_prob"]) < 0.01, m

    agr = client.post('/api/agreement', json={"id": image_id}).get_json()
    assert agr["success"] and len(agr["pairs"]) == 3
    for p in agr["pairs"]:
        assert -1.0 <= p["spearman"] <= 1.0 and 0.0 <= p["top10_iou"] <= 1.0

    assert client.post('/api/explain/bogus', json={"id": image_id}).status_code == 404
    assert client.post('/api/explain/shap', json={"id": "missing"}).status_code == 404


def test_dashboard_links_to_comparison():
    client = app_module.app.test_client()
    with open(FAKE_IMG, "rb") as f:
        resp = client.post('/predict', data={'imgfile': (io.BytesIO(f.read()), 'fake.jpg')},
                           content_type='multipart/form-data')
    html = resp.data.decode()
    assert "Compare with SHAP &amp; LIME" in html
    assert "/compare?id=" in html
