"""
xai_engine.py - Explainable AI (XAI) Engine for Deepfake Detection System
Implements:
1. Vision Transformer Grad-CAM with patch relevance (14x14 SigLIP tokens)
2. A trained sequential Concept Bottleneck Model (cbm_model.py): the detector's
   frozen vision encoder -> 5 concept heads -> explicit 5-value bottleneck ->
   REAL/FAKE task head that reads only the bottleneck. It is an additional model;
   the detector's own verdict is unchanged.
3. Automatically measured concept targets for display next to the CBM's predictions:
   a YuNet face detector places facial regions from landmarks, classical image
   statistics are measured in each region (forensic_features.py) and scored against
   authentic Train images (concept_calibration.py). Not human-verified ground truth.
4. Concept leakage: share of Grad-CAM relevance outside the detected face
5. Region heatmap overlays
6. Human intervention: edited bottleneck values are passed through the CBM's task head
"""

import io
import os
import json
import base64
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2

from forensic_features import FaceRegionAnalyzer, CONCEPT_FEATURES, NOT_ANALYZED
from concept_calibration import ConceptCalibrator
from cbm_model import load_cbm, extract_embedding, CONCEPT_IDS, CBM_DIR

# Display metadata. Descriptions state only what is actually measured.
FORENSIC_CONCEPTS = {
    "boundary": {
        "name": "Facial Boundary & Blending Seams",
        "description": "Sharpness, noise level and colour continuity along the detected face outline compared with the face interior and surroundings.",
        "icon": "fa-vector-square",
    },
    "eyes": {
        "name": "Orbital & Ocular Inconsistencies",
        "description": "Left/right eye symmetry, corneal highlight positions, sharpness agreement between the eyes and ocular texture.",
        "icon": "fa-eye",
    },
    "mouth": {
        "name": "Perioral & Dental Irregularities",
        "description": "Lip-boundary edge strength and high-frequency texture in the mouth region relative to the rest of the face.",
        "icon": "fa-teeth-open",
    },
    "skin": {
        "name": "Dermal Texture & Frequency Smoothing",
        "description": "High-frequency energy, spectral high-frequency ratio and noise level on cheek and forehead skin relative to the whole image.",
        "icon": "fa-fingerprint",
    },
    "lighting": {
        "name": "Illumination & Chromatic Incoherence",
        "description": "Shading direction and estimated light-source colour on the face compared with its immediate surroundings.",
        "icon": "fa-sun",
    },
}

REGION_ZONES = {"boundary": "zone_boundary", "eyes": "zone_eyes", "mouth": "zone_mouth",
                "skin": "zone_skin", "lighting": "zone_lighting"}

WEAK_AUC = 0.55  # below this Test AUC a concept is labelled as having no reliable REAL/FAKE signal


class DeepfakeXAIEngine:
    def __init__(self, grid_size=14):
        self.grid_size = grid_size  # 14x14 tokens for SigLIP 224x224 (patch size 16)
        self.init_errors = []
        try:
            self.analyzer = FaceRegionAnalyzer()
        except Exception as e:
            self.analyzer = None
            self.init_errors.append(str(e))
        try:
            self.calibrator = ConceptCalibrator()  # measured targets, for display only
        except Exception as e:
            self.calibrator = None
            self.init_errors.append(str(e))
        try:
            self.cbm, self.cbm_meta = load_cbm()
        except Exception as e:
            self.cbm, self.cbm_meta = None, None
            self.init_errors.append(str(e))
        self.cbm_eval = None  # Test-set metrics written by eval_cbm.py (optional, for UI notes)
        report = os.path.join(CBM_DIR, "eval_report.json")
        if os.path.exists(report):
            with open(report) as f:
                self.cbm_eval = json.load(f)
        for err in self.init_errors:
            print(f"XAI engine warning: {err}")
        if self.cbm is None:
            print("XAI engine: the trained CBM is not available yet. The detector, Grad-CAM, heatmaps, leakage, "
                  "SHAP and LIME still work; the CBM concept panel and Intervention Studio stay disabled until "
                  "`python build_cbm_dataset.py` and `python train_cbm.py` have produced models/cbm/.")

    def _to_grid(self, mask):
        """Area-average an image-resolution mask onto the token grid (processor resizes to 224x224 without cropping)."""
        return cv2.resize(mask.astype(np.float32), (self.grid_size, self.grid_size), interpolation=cv2.INTER_AREA)

    def compute_gradcam(self, model, pixel_values, target_class=0):
        """
        Compute token-level Grad-CAM relevance map from the final encoder layer
        of SiglipForImageClassification.
        target_class: 0 = FAKE, 1 = REAL
        """
        model.eval()
        activations = []
        gradients = []

        last_layer = model.vision_model.encoder.layers[-1]

        def forward_hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            activations.append(hidden)

        def backward_hook(module, grad_in, grad_out):
            grad = grad_out[0] if isinstance(grad_out, tuple) else grad_out
            gradients.append(grad)

        h_fwd = last_layer.register_forward_hook(forward_hook)
        h_bwd = last_layer.register_full_backward_hook(backward_hook)

        # Ensure gradient tracking
        pixel_input = pixel_values.clone().detach().requires_grad_(True)
        outputs = model(pixel_values=pixel_input)
        logits = outputs.logits

        # Backpropagate on target class
        model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        h_fwd.remove()
        h_bwd.remove()

        if len(activations) == 0 or len(gradients) == 0:
            return np.ones((self.grid_size, self.grid_size), dtype=np.float32) / (self.grid_size ** 2), logits.detach()

        act = activations[0].squeeze(0)  # (196, 768)
        grad = gradients[0].squeeze(0)   # (196, 768)

        # Token-wise gradient-weighted relevance
        relevance = (act * grad).sum(dim=-1)  # (196,)
        relevance = F.relu(relevance)         # only positive evidence

        relevance_map = relevance.view(self.grid_size, self.grid_size).detach().cpu().numpy()

        denom = relevance_map.max() - relevance_map.min()
        if denom > 1e-8:
            relevance_map = (relevance_map - relevance_map.min()) / denom
        else:
            relevance_map = np.ones_like(relevance_map) * 0.5

        return relevance_map, logits.detach()

    def generate_heatmap_overlay(self, original_pil_image, relevance_grid, alpha=0.55, colormap=cv2.COLORMAP_JET):
        """
        Upsample token grid relevance to image dimensions and overlay onto image.
        Returns a base64-encoded JPEG data URL string.
        """
        orig_img = np.array(original_pil_image)
        h, w = orig_img.shape[:2]

        # Interpolate 14x14 grid to full resolution
        relevance_resized = cv2.resize(relevance_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        relevance_resized = np.clip(relevance_resized, 0.0, 1.0)

        # Convert to 8-bit heatmap
        heatmap_uint8 = np.uint8(255 * relevance_resized)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

        # Alpha blend with original image
        blended = (alpha * colored_heatmap + (1.0 - alpha) * orig_img).astype(np.uint8)

        # Convert to Base64
        pil_blended = Image.fromarray(blended)
        buffered = io.BytesIO()
        pil_blended.save(buffered, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{img_b64}"

    def explain(self, pil_image, model, processor, device="cpu"):
        """
        Full forensic analysis of one image:
        - classifier verdict + Grad-CAM relevance
        - face detection and region-grounded forensic measurements
        - CBM: predicted concept bottleneck values and the CBM's own REAL/FAKE output
        - measured concept targets (automatic, display only)
        - spatial leakage of relevance outside the detected face
        - agreement between the CBM and the detector
        """
        inputs = processor(images=pil_image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        # Forward pass & Grad-CAM for FAKE class (class 0)
        relevance_fake, logits = self.compute_gradcam(model, pixel_values, target_class=0)

        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        fake_prob = float(probs[0])
        real_prob = float(probs[1])
        verdict = "REAL" if int(np.argmax(probs)) == 1 else "FAKE"
        confidence = float(np.max(probs) * 100.0)

        heatmaps = {"global": self.generate_heatmap_overlay(pil_image, relevance_fake, alpha=0.55)}
        total_relevance = float(np.sum(relevance_fake)) + 1e-8

        # -----------------------------------------------------------------
        # 1. Face regions and forensic measurements
        # -----------------------------------------------------------------
        if self.analyzer is None:
            analysis = {"face_found": False, "reason": "Face detector not loaded", "regions": None, "features": {}}
        else:
            analysis = self.analyzer.analyze(pil_image)

        # CBM: frozen detector encoder -> concept heads -> bottleneck -> task head.
        # extract_embedding() runs under no_grad and only reads the detector.
        if self.cbm is not None:
            emb = extract_embedding(model, pixel_values).cpu()
            with torch.no_grad():
                bottleneck, cbm_logit = self.cbm(emb)
            bottleneck = bottleneck[0].numpy()
            cbm_fake_prob = float(torch.sigmoid(cbm_logit)[0])
            predicted = {cid: float(v) for cid, v in zip(CONCEPT_IDS, bottleneck)}
        else:
            cbm_fake_prob, predicted = None, {}

        if self.calibrator is not None and analysis["face_found"]:
            measured = self.calibrator.score(analysis["features"])
        else:
            measured = {cid: None for cid in FORENSIC_CONCEPTS}
        unavailable_reason = analysis["reason"] if self.calibrator is not None else \
            "concept targets missing (run build_cbm_dataset.py)"

        regions = analysis.get("regions")
        threshold = self.calibrator.threshold if self.calibrator else 90.0
        test_concepts = (self.cbm_eval or {}).get("concept_prediction", {})

        concept_results = {}
        for cid, meta in FORENSIC_CONCEPTS.items():
            score = predicted.get(cid)
            target = measured.get(cid)
            used = list(CONCEPT_FEATURES[cid].values())
            ev = test_concepts.get(cid, {})

            attention = None
            if regions is not None:
                zone = self._to_grid(regions[REGION_ZONES[cid]])
                attention = round(100.0 * float(np.sum(relevance_fake * zone)) / total_relevance, 1)
                heatmaps[cid] = self.generate_heatmap_overlay(
                    pil_image, relevance_fake * zone, alpha=0.6,
                    colormap=cv2.COLORMAP_MAGMA if cid in ["eyes", "boundary"] else cv2.COLORMAP_JET
                )
            else:
                heatmaps[cid] = None  # filled with the original image below

            if score is None:
                status, anomalous = "UNAVAILABLE", False
            else:
                anomalous = score >= threshold
                status = "SUSPICIOUS" if anomalous else "AUTHENTIC"

            notes = []
            if score is None:
                notes.append("Not scored: the trained CBM is not available (run train_cbm.py).")
            else:
                notes.append(f"CBM-predicted bottleneck value {score:.1f}.")
            if target is not None:
                notes.append(f"Automatically measured target {target:.1f} (not human-verified), from: " + "; ".join(used) + ".")
            else:
                notes.append(f"Measured target unavailable ({unavailable_reason or 'no measurable features'}).")
            if NOT_ANALYZED.get(cid):
                notes.append(f"Not analysed: {NOT_ANALYZED[cid]}.")
            auc = ev.get("label_auc_predicted")
            if ev:
                reliability = "no reliable REAL/FAKE signal" if round(auc, 2) < WEAK_AUC else "weak-to-moderate REAL/FAKE signal"
                notes.append(f"Test set: prediction R\u00b2 {ev['r2']:.2f} vs. target; AUC {auc:.2f} ({reliability}).")
            if attention is not None:
                notes.append(f"Detector attention in region: {attention}%.")

            concept_results[cid] = {
                "name": meta["name"],
                "description": meta["description"],
                "icon": meta["icon"],
                "available": score is not None,
                "score": None if score is None else round(score, 1),
                "measured": None if target is None else round(target, 1),
                "status": status,
                "is_anomalous": bool(anomalous),
                "eval_auc": auc,
                "attention_share": attention,
                "evidence": " ".join(notes),
            }

        # Region tabs fall back to the plain original image when no face is available
        if regions is None:
            buf = io.BytesIO()
            pil_image.convert("RGB").save(buf, format="JPEG", quality=90)
            orig = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
            for cid in FORENSIC_CONCEPTS:
                heatmaps[cid] = orig

        # -----------------------------------------------------------------
        # 2. Concept Leakage: relevance falling outside the detected face
        # -----------------------------------------------------------------
        if regions is not None:
            face_union = self._to_grid(np.clip(regions["face_full"] + regions["zone_boundary"], 0, 1))
            bg_relevance = float(np.sum(relevance_fake * (1.0 - face_union)))
            spatial_leakage_pct = round(float(np.clip(bg_relevance / total_relevance, 0.0, 1.0)) * 100.0, 1)
            locality_faithfulness_pct = round(100.0 - spatial_leakage_pct, 1)

            if spatial_leakage_pct < 18.0:
                leakage_assessment = "Low Leakage (High Locality Faithfulness)"
                leakage_color = "status-good"
                leakage_details = "Most of the model's relevance lies on the detected face. Little relevance falls on the background."
            elif spatial_leakage_pct < 32.0:
                leakage_assessment = "Moderate Leakage (Acceptable Grounding)"
                leakage_color = "status-warn"
                leakage_details = "Some relevance falls outside the detected face, but the face region still dominates."
            else:
                leakage_assessment = "Elevated Leakage (Shortcut Vulnerability)"
                leakage_color = "status-danger"
                leakage_details = "A large share of relevance falls outside the detected face. The decision may rely on background or compression cues."
        else:
            spatial_leakage_pct = None
            locality_faithfulness_pct = None
            leakage_assessment = "Not Available"
            leakage_color = "status-warn"
            leakage_details = f"Leakage needs a detected face to separate face from background ({unavailable_reason})."

        # -----------------------------------------------------------------
        # 3. CBM output and its agreement with the detector
        # -----------------------------------------------------------------
        if cbm_fake_prob is not None:
            bottleneck_faithfulness = round((1.0 - abs(fake_prob - cbm_fake_prob)) * 100.0, 1)
            cf = self._verdict(cbm_fake_prob)
        else:
            bottleneck_faithfulness = None
            cf = {"verdict": "N/A", "confidence": None}

        if bottleneck_faithfulness is None:
            bottleneck_color = "status-warn"
        elif bottleneck_faithfulness >= 80.0:
            bottleneck_color = "status-good"
        elif bottleneck_faithfulness >= 60.0:
            bottleneck_color = "status-warn"
        else:
            bottleneck_color = "status-danger"

        return {
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "fake_prob": round(fake_prob * 100.0, 2),
            "real_prob": round(real_prob * 100.0, 2),
            "concepts": concept_results,
            "concept_threshold": threshold,
            "face_found": bool(analysis["face_found"]),
            "heatmaps": heatmaps,
            "spatial_leakage": spatial_leakage_pct,
            "locality_faithfulness": locality_faithfulness_pct,
            "leakage_assessment": leakage_assessment,
            "leakage_color": leakage_color,
            "leakage_details": leakage_details,
            "bottleneck_faithfulness": bottleneck_faithfulness,
            "bottleneck_color": bottleneck_color,
            "cf_verdict": cf["verdict"],
            "cf_confidence": cf["confidence"],
            "cbm_fake_prob": None if cbm_fake_prob is None else round(cbm_fake_prob * 100.0, 2),
            "cbm_concepts": {cid: c["score"] for cid, c in concept_results.items() if c["available"]},
        }

    @staticmethod
    def _verdict(fake_prob):
        if fake_prob >= 0.5:
            return {"verdict": "FAKE", "confidence": round(fake_prob * 100.0, 2)}
        return {"verdict": "REAL", "confidence": round((1.0 - fake_prob) * 100.0, 2)}

    def intervene(self, concept_values):
        """
        Human-in-the-loop intervention on the CBM: the five (possibly edited) bottleneck
        values go through the trained task head, which reads nothing else. The vision
        encoder and the detector are not re-run. All five concepts must be supplied.
        """
        if self.cbm is None:
            raise RuntimeError("Trained CBM not available (run build_cbm_dataset.py and train_cbm.py)")
        missing = [cid for cid in CONCEPT_IDS if cid not in concept_values]
        if missing:
            raise ValueError(f"Missing concept values: {', '.join(missing)}")
        values = {cid: float(np.clip(float(concept_values[cid]), 0.0, 100.0)) for cid in CONCEPT_IDS}
        fake_prob = float(self.cbm.predict_from_concepts([[values[c] for c in CONCEPT_IDS]])[0])
        result = self._verdict(fake_prob)
        return {
            **result,
            "fake_prob": round(fake_prob * 100.0, 2),
            "real_prob": round((1.0 - fake_prob) * 100.0, 2),
            "intervened_concepts": values,
        }
