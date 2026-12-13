"""
test_cbm.py - Tests for the trained sequential Concept Bottleneck Model.

Checks that
  * the CBM's task head reads only the 5 bottleneck values, and its output depends on them;
  * the CBM's embedding is exactly the detector's classifier input (frozen backbone);
  * running the CBM leaves the detector's parameters and predictions untouched;
  * Reset semantics: the unedited bottleneck reproduces the baseline CBM output exactly;
  * the saved metadata labels the concept targets as automatic, not human-verified.

Needs models/cbm/cbm_heads.pt (train_cbm.py) and Dataset/Test images. Run: pytest -q test_cbm.py
"""

import os
import numpy as np
import pytest
import torch
from PIL import Image

import app as app_module
from cbm_model import CONCEPT_IDS, extract_embedding

FAKE_IMG = "Dataset/Test/Fake/fake_5.jpg"
REAL_IMG = "Dataset/Test/Real/real_5.jpg"

pytestmark = pytest.mark.skipif(
    app_module.model is None or app_module.xai_engine.cbm is None or not os.path.exists(FAKE_IMG),
    reason="detector, trained CBM or test images not available",
)


@pytest.fixture(scope="module")
def engine():
    return app_module.xai_engine


def _pixels(path):
    img = Image.open(path).convert("RGB")
    return img, app_module.processor(images=img, return_tensors="pt")["pixel_values"].to(app_module.device)


def test_task_head_reads_only_bottleneck(engine):
    first = next(engine.cbm.task_head.parameters())
    assert first.shape[1] == len(CONCEPT_IDS) == 5


def test_output_depends_on_each_concept(engine):
    base = np.full((1, 5), 50.0)
    for k, cid in enumerate(CONCEPT_IDS):
        lo, hi = base.copy(), base.copy()
        lo[0, k], hi[0, k] = 0.0, 100.0
        delta = abs(float(engine.cbm.predict_from_concepts(hi)[0] - engine.cbm.predict_from_concepts(lo)[0]))
        assert delta > 1e-6, f"CBM output does not depend on concept '{cid}'"


def test_forward_equals_task_head_on_bottleneck(engine):
    _, pv = _pixels(FAKE_IMG)
    emb = extract_embedding(app_module.model, pv).cpu()
    with torch.no_grad():
        concepts, logit = engine.cbm(emb)
    via_bottleneck = engine.cbm.predict_from_concepts(concepts.numpy())
    assert np.allclose(torch.sigmoid(logit).numpy(), via_bottleneck, atol=1e-7)


def test_embedding_is_detector_classifier_input():
    _, pv = _pixels(FAKE_IMG)
    emb = extract_embedding(app_module.model, pv)
    with torch.no_grad():
        direct = app_module.model(pixel_values=pv).logits.float()
        via = app_module.model.classifier(emb).float()
    assert torch.allclose(direct, via, atol=1e-4)


def test_cbm_does_not_change_detector(engine):
    img, pv = _pixels(REAL_IMG)
    params_before = [p.detach().clone() for p in app_module.model.parameters()]
    with torch.no_grad():
        logits_before = app_module.model(pixel_values=pv).logits.clone()
    with app_module.MODEL_LOCK:
        r = engine.explain(img, app_module.model, app_module.processor, device=app_module.device)
    engine.intervene({c: 10.0 for c in CONCEPT_IDS})
    with torch.no_grad():
        logits_after = app_module.model(pixel_values=pv).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(params_before, app_module.model.parameters()))
    p_fake = torch.softmax(logits_after.float(), 1)[0, 0].item() * 100
    assert abs(r["fake_prob"] - p_fake) < 0.01  # dashboard verdict is still the detector's


def test_reset_restores_baseline(engine):
    img, _ = _pixels(FAKE_IMG)
    with app_module.MODEL_LOCK:
        r = engine.explain(img, app_module.model, app_module.processor, device=app_module.device)
    edited = engine.intervene({c: (0.0 if r["cbm_concepts"][c] > 50 else 100.0) for c in CONCEPT_IDS})
    restored = engine.intervene(r["cbm_concepts"])
    assert restored["verdict"] == r["cf_verdict"]
    assert restored["confidence"] == r["cf_confidence"]
    assert restored["fake_prob"] == r["cbm_fake_prob"]
    assert edited["fake_prob"] != restored["fake_prob"]


def test_label_provenance_recorded(engine):
    assert "not human-verified" in engine.cbm_meta["concept_label_provenance"]
    assert engine.cbm_meta["training"].startswith("sequential")


# ----------------------------------------------------------------------
# Leakage-mitigation variant (decision direction projected out)
# ----------------------------------------------------------------------
MITIGATED = "models/cbm/variants/detector_direction_removed/cbm_heads.pt"


@pytest.mark.skipif(not os.path.exists(MITIGATED), reason="mitigated CBM variant not trained")
def test_mitigated_variant_removes_detector_direction():
    from cbm_model import load_cbm, detector_decision_direction
    cbm, meta = load_cbm(MITIGATED)
    assert meta["leakage_mitigation"] == "remove-detector-direction"
    u = cbm.concept_heads.removed_direction
    W = app_module.model.classifier.weight.detach().float().cpu()
    expected = (W[0] - W[1]) / (W[0] - W[1]).norm()
    assert torch.allclose(u, expected, atol=1e-6)            # the live detector's decision direction
    assert torch.allclose(u, detector_decision_direction(), atol=1e-6)
    _, pv = _pixels(FAKE_IMG)
    emb = extract_embedding(app_module.model, pv).cpu()
    with torch.no_grad():
        c1, _ = cbm(emb)
        c2, _ = cbm(emb + 5.0 * u)                          # moving along the removed direction
    assert torch.allclose(c1, c2, atol=0.11)                 # concepts unchanged (up to 0.1 rounding)


def test_active_cbm_has_no_projection(engine):
    assert not bool(engine.cbm.concept_heads.removed_direction.any())
