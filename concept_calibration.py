"""
concept_calibration.py - Turns raw forensic measurements into concept scores.

Scoring is empirical and relative to AUTHENTIC images:
  1. Each raw feature is oriented so that larger = more like the fake images
     (direction chosen from its AUC on the fit set).
  2. Feature percentile = % of authentic reference images with a less extreme value.
  3. Concept raw score = mean of its feature percentiles, weighted by each
     feature's discriminative power |AUC - 0.5| on the fit set.
  4. Concept score (0-100) = percentile of that raw score among authentic references.
     A score of 90 means "more anomalous than 90% of real faces".

The concept bottleneck (concept scores -> fake probability) is a logistic
regression fitted on the same fit set. Concept AUCs and bottleneck accuracy are
measured on a separate held-out split (Dataset/Test).

Run:  python concept_calibration.py         (writes models/concept_calibration.npz)
"""

import os
import json
import glob
import argparse
import numpy as np

from forensic_features import CONCEPT_FEATURES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_PATH = os.path.join(BASE_DIR, "models", "concept_calibration.npz")

SUSPICIOUS_THRESHOLD = 90.0  # concept score (authentic-reference percentile) at/above which a concept is SUSPICIOUS


def _auc(neg, pos):
    """Mann-Whitney AUC: P(pos > neg)."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return 0.5
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _pct(sorted_ref, v):
    return 100.0 * np.searchsorted(sorted_ref, v, side="right") / len(sorted_ref)


class ConceptCalibrator:
    def __init__(self, path=CALIBRATION_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Concept calibration not found at {path}. Run concept_calibration.py.")
        data = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(data["meta"]))
        self.feature_ref = {k[len("ref_"):]: data[k] for k in data.files if k.startswith("ref_")}
        self.concept_ref = {k[len("cref_"):]: data[k] for k in data.files if k.startswith("cref_")}

    @property
    def threshold(self):
        return self.meta["threshold"]

    def feature_percentiles(self, feats):
        out = {}
        for name, value in feats.items():
            fm = self.meta["features"].get(name)
            if fm is None or name not in self.feature_ref:
                continue
            out[name] = _pct(self.feature_ref[name], fm["direction"] * value)
        return out

    def concept_raw(self, cid, feat_pcts):
        names = [n for n in CONCEPT_FEATURES[cid] if n in feat_pcts]
        if not names:
            return None
        w = np.array([self.meta["features"][n]["weight"] for n in names])
        p = np.array([feat_pcts[n] for n in names])
        return float((w * p).sum() / w.sum())

    def score(self, feats):
        """Returns {cid: dict(score, features_used, feature_percentiles)}; score None if not measurable."""
        fp = self.feature_percentiles(feats)
        out = {}
        for cid in CONCEPT_FEATURES:
            raw = self.concept_raw(cid, fp)
            score = None if raw is None else float(_pct(self.concept_ref[cid], raw))
            out[cid] = {
                "score": score,
                "features": {n: fp[n] for n in CONCEPT_FEATURES[cid] if n in fp},
            }
        return out

    def bottleneck_prob(self, concept_scores):
        """Fake probability from the fitted logistic bottleneck. Missing concepts use the fit-set mean."""
        lr = self.meta["bottleneck"]
        z = lr["bias"]
        for cid, wt in lr["weights"].items():
            v = concept_scores.get(cid)
            if v is None:
                v = lr["means"][cid]
            z += wt * (float(v) / 100.0)
        return float(1.0 / (1.0 + np.exp(-z)))


# ----------------------------------------------------------------------
# Calibration script
# ----------------------------------------------------------------------
def _extract(paths):
    from PIL import Image
    from forensic_features import FaceRegionAnalyzer
    fa = FaceRegionAnalyzer()
    out = []
    for p in paths:
        try:
            r = fa.analyze(Image.open(p))
            out.append(r["features"] if r["face_found"] else None)
        except Exception:
            out.append(None)
    return out


def _extract_parallel(paths, workers):
    if workers <= 1:
        return _extract(paths)
    from multiprocessing import Pool
    chunks = [paths[i::workers] for i in range(workers)]
    with Pool(workers) as pool:
        parts = pool.map(_extract, chunks)
    out = [None] * len(paths)
    for i, part in enumerate(parts):
        out[i::workers] = part
    return out


def _sample(folder, n, rng):
    files = sorted(glob.glob(os.path.join(folder, "*")))
    idx = rng.choice(len(files), size=min(n, len(files)), replace=False)
    return [files[i] for i in idx]


def calibrate(data_root, n_fit, n_eval, workers, seed=0):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    sets = {
        "fit_real": _sample(os.path.join(data_root, "Validation", "Real"), n_fit, rng),
        "fit_fake": _sample(os.path.join(data_root, "Validation", "Fake"), n_fit, rng),
        "eval_real": _sample(os.path.join(data_root, "Test", "Real"), n_eval, rng),
        "eval_fake": _sample(os.path.join(data_root, "Test", "Fake"), n_eval, rng),
    }
    feats = {}
    for k, paths in sets.items():
        print(f"Extracting features: {k} ({len(paths)} images)")
        feats[k] = [f for f in _extract_parallel(paths, workers) if f is not None]
        print(f"  faces analysed: {len(feats[k])}/{len(paths)}")

    def column(rows, name):
        return np.array([r[name] for r in rows if name in r], np.float64)

    meta = {"threshold": SUSPICIOUS_THRESHOLD, "features": {}, "concepts": {}, "bottleneck": {},
            "n_fit_real": len(feats["fit_real"]), "n_fit_fake": len(feats["fit_fake"]),
            "n_eval_real": len(feats["eval_real"]), "n_eval_fake": len(feats["eval_fake"]),
            "fit_split": "Validation", "eval_split": "Test"}
    arrays = {}

    all_features = [n for c in CONCEPT_FEATURES.values() for n in c]
    for name in all_features:
        r, f = column(feats["fit_real"], name), column(feats["fit_fake"], name)
        auc = _auc(r, f)
        direction = 1.0 if auc >= 0.5 else -1.0
        oriented_auc = max(auc, 1.0 - auc)
        meta["features"][name] = {"direction": direction, "fit_auc": round(oriented_auc, 4),
                                  "weight": max(oriented_auc - 0.5, 0.01)}
        arrays["ref_" + name] = np.sort(direction * r)
        print(f"  {name:18s} fit AUC {oriented_auc:.3f} (direction {'+' if direction > 0 else '-'})")

    # Temporary calibrator over the fit-set references to compute concept raw scores.
    tmp = ConceptCalibrator.__new__(ConceptCalibrator)
    tmp.meta = meta
    tmp.feature_ref = {n: arrays["ref_" + n] for n in all_features}

    def raws(rows, cid):
        vals = [tmp.concept_raw(cid, tmp.feature_percentiles(r)) for r in rows]
        return np.array([np.nan if v is None else v for v in vals], np.float64)

    for cid in CONCEPT_FEATURES:
        arrays["cref_" + cid] = np.sort(raws(feats["fit_real"], cid)[~np.isnan(raws(feats["fit_real"], cid))])
    tmp.concept_ref = {cid: arrays["cref_" + cid] for cid in CONCEPT_FEATURES}

    def concept_matrix(rows):
        return np.array([[np.nan if s["score"] is None else s["score"] for s in tmp.score(r).values()] for r in rows])

    cids = list(CONCEPT_FEATURES)
    Xr, Xf = concept_matrix(feats["fit_real"]), concept_matrix(feats["fit_fake"])
    Er, Ef = concept_matrix(feats["eval_real"]), concept_matrix(feats["eval_fake"])

    for j, cid in enumerate(cids):
        er, ef = Er[:, j][~np.isnan(Er[:, j])], Ef[:, j][~np.isnan(Ef[:, j])]
        fpr = float(np.mean(er >= SUSPICIOUS_THRESHOLD)) if len(er) else None
        tpr = float(np.mean(ef >= SUSPICIOUS_THRESHOLD)) if len(ef) else None
        meta["concepts"][cid] = {"eval_auc": round(_auc(er, ef), 4),
                                 "eval_flag_rate_real": None if fpr is None else round(fpr, 4),
                                 "eval_flag_rate_fake": None if tpr is None else round(tpr, 4)}
        print(f"  concept {cid:9s} test AUC {meta['concepts'][cid]['eval_auc']:.3f} | "
              f"flagged SUSPICIOUS: real {fpr:.1%}, fake {tpr:.1%}")

    X = np.vstack([Xr, Xf])
    y = np.concatenate([np.zeros(len(Xr)), np.ones(len(Xf))])
    means = np.nanmean(X, 0)
    X = np.where(np.isnan(X), means, X) / 100.0
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    E = np.vstack([Er, Ef])
    ey = np.concatenate([np.zeros(len(Er)), np.ones(len(Ef))])
    E = np.where(np.isnan(E), means, E) / 100.0
    p = lr.predict_proba(E)[:, 1]
    meta["bottleneck"] = {
        "weights": {cid: float(w) for cid, w in zip(cids, lr.coef_[0])},
        "bias": float(lr.intercept_[0]),
        "means": {cid: float(m) for cid, m in zip(cids, means)},
        "eval_accuracy": round(float(np.mean((p >= 0.5) == ey)), 4),
        "eval_auc": round(_auc(p[ey == 0], p[ey == 1]), 4),
    }
    print(f"  bottleneck weights {meta['bottleneck']['weights']} bias {meta['bottleneck']['bias']:.3f}")
    print(f"  bottleneck test accuracy {meta['bottleneck']['eval_accuracy']:.3f}, AUC {meta['bottleneck']['eval_auc']:.3f}")

    os.makedirs(os.path.dirname(CALIBRATION_PATH), exist_ok=True)
    np.savez_compressed(CALIBRATION_PATH, meta=np.array(json.dumps(meta)), **arrays)
    print(f"Saved {CALIBRATION_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calibrate forensic concept scores against authentic images.")
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "Dataset"))
    ap.add_argument("--n-fit", type=int, default=2000, help="images per class from Dataset/Validation")
    ap.add_argument("--n-eval", type=int, default=1000, help="images per class from Dataset/Test")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    calibrate(args.data, args.n_fit, args.n_eval, args.workers)
