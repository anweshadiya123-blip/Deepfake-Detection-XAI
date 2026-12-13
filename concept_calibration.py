"""
concept_calibration.py - Turns raw forensic measurements into the CBM's concept TARGETS.

These targets are AUTOMATICALLY DERIVED weak labels, not human-verified annotations.
They are reproducible measurements of image statistics inside landmark-placed facial
regions (forensic_features.py). They do not state that a region was manipulated.

Scoring is relative to AUTHENTIC images of the TRAIN split only:
  1. Each raw feature is oriented so that larger = more like the fake training images
     (direction chosen from its AUC on Train).
  2. Feature percentile = % of authentic Train images with a less extreme value.
  3. Concept raw score = mean of its feature percentiles, weighted by each feature's
     discriminative power |AUC - 0.5| on Train.
  4. Concept score (0-100) = percentile of that raw score among authentic Train images.
     A score of 90 means "more unusual than 90% of authentic training faces".

Validation and Test images are scored with the Train references, never refitted, so
there is no leakage into the evaluation splits.

This module replaces the earlier post-hoc logistic bottleneck. The bottleneck and the
task classifier now live in cbm_model.py and are trained by train_cbm.py.
"""

import os
import json
import numpy as np

from forensic_features import CONCEPT_FEATURES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGETS_PATH = os.path.join(BASE_DIR, "models", "cbm", "concept_targets.npz")

SUSPICIOUS_THRESHOLD = 90.0  # concept score (authentic-reference percentile) at/above which a concept is SUSPICIOUS
FEATURE_NAMES = [n for c in CONCEPT_FEATURES.values() for n in c]
CONCEPT_IDS = list(CONCEPT_FEATURES)
LABEL_PROVENANCE = ("automatic: forensic_features.py measurements scored against authentic Train images "
                    "(concept_calibration.py); not human-verified annotations")


def _auc(neg, pos):
    """Mann-Whitney AUC: P(pos > neg), ties averaged."""
    neg, pos = np.asarray(neg, np.float64), np.asarray(pos, np.float64)
    if len(neg) == 0 or len(pos) == 0:
        return 0.5
    allv = np.concatenate([neg, pos])
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _pct(sorted_ref, v):
    return 100.0 * np.searchsorted(sorted_ref, v, side="right") / len(sorted_ref)


class ConceptCalibrator:
    """Scores raw feature measurements against the Train-split authentic references."""

    def __init__(self, path=TARGETS_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Concept targets not found at {path}. Run build_cbm_dataset.py.")
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"]))
        self.feature_ref = {k[len("ref_"):]: data[k] for k in data.files if k.startswith("ref_")}
        self.concept_ref = {k[len("cref_"):]: data[k] for k in data.files if k.startswith("cref_")}

    @property
    def threshold(self):
        return self.meta["threshold"]

    def score_matrix(self, F):
        """F: (N, 14) raw features in FEATURE_NAMES order, NaN = missing. Returns (N, 5) scores, NaN = not measurable."""
        F = np.asarray(F, np.float64)
        P = np.full(F.shape, np.nan)
        for j, name in enumerate(FEATURE_NAMES):
            ok = np.isfinite(F[:, j])
            P[ok, j] = _pct(self.feature_ref[name], self.meta["features"][name]["direction"] * F[ok, j])
        out = np.full((len(F), len(CONCEPT_IDS)), np.nan)
        for k, cid in enumerate(CONCEPT_IDS):
            cols = [FEATURE_NAMES.index(n) for n in CONCEPT_FEATURES[cid]]
            w = np.array([self.meta["features"][FEATURE_NAMES[c]]["weight"] for c in cols])
            p = P[:, cols]
            mask = np.isfinite(p)
            wsum = (mask * w).sum(1)
            raw = np.where(wsum > 0, np.nansum(np.where(mask, p, 0.0) * w, 1) / np.maximum(wsum, 1e-12), np.nan)
            ok = np.isfinite(raw)
            out[ok, k] = _pct(self.concept_ref[cid], raw[ok])
        return out

    def score(self, feats):
        """feats: dict from FaceRegionAnalyzer.analyze()['features'] -> {cid: score or None}."""
        row = np.array([[feats.get(n, np.nan) for n in FEATURE_NAMES]], np.float64)
        s = self.score_matrix(row)[0]
        return {cid: (None if not np.isfinite(v) else float(v)) for cid, v in zip(CONCEPT_IDS, s)}


def fit_targets(F_train, is_fake_train, path=TARGETS_PATH):
    """
    Fit the reference distributions on the TRAIN split only and save them.
    F_train: (N, 14) raw features (NaN = missing / no face). is_fake_train: (N,) 0/1.
    """
    F = np.asarray(F_train, np.float64)
    y = np.asarray(is_fake_train).astype(bool)
    meta = {"threshold": SUSPICIOUS_THRESHOLD, "features": {}, "fit_split": "Train",
            "provenance": LABEL_PROVENANCE,
            "n_fit_real_with_face": int((~y & np.isfinite(F).any(1)).sum()),
            "n_fit_fake_with_face": int((y & np.isfinite(F).any(1)).sum())}
    arrays = {}
    for j, name in enumerate(FEATURE_NAMES):
        col = F[:, j]
        r, f = col[~y & np.isfinite(col)], col[y & np.isfinite(col)]
        auc = _auc(r, f)
        direction = 1.0 if auc >= 0.5 else -1.0
        oriented = max(auc, 1.0 - auc)
        meta["features"][name] = {"direction": direction, "train_auc": round(oriented, 4),
                                  "weight": max(oriented - 0.5, 0.01)}
        arrays["ref_" + name] = np.sort(direction * r)

    cal = ConceptCalibrator.__new__(ConceptCalibrator)
    cal.meta, cal.feature_ref, cal.concept_ref = meta, {n: arrays["ref_" + n] for n in FEATURE_NAMES}, {}
    # concept raw-score references: computed with an identity concept_ref pass
    real_rows = F[~y]
    for cid in CONCEPT_IDS:
        cols = [FEATURE_NAMES.index(n) for n in CONCEPT_FEATURES[cid]]
        w = np.array([meta["features"][FEATURE_NAMES[c]]["weight"] for c in cols])
        P = np.full((len(real_rows), len(cols)), np.nan)
        for i, c in enumerate(cols):
            ok = np.isfinite(real_rows[:, c])
            P[ok, i] = _pct(cal.feature_ref[FEATURE_NAMES[c]], meta["features"][FEATURE_NAMES[c]]["direction"] * real_rows[ok, c])
        mask = np.isfinite(P)
        wsum = (mask * w).sum(1)
        raw = np.nansum(np.where(mask, P, 0.0) * w, 1) / np.maximum(wsum, 1e-12)
        arrays["cref_" + cid] = np.sort(raw[wsum > 0])

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
    return ConceptCalibrator(path)
