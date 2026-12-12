"""
explainers.py - SHAP and LIME explanations for the existing deepfake classifier,
plus a side-by-side comparison with the existing CBM / Grad-CAM explanation.

Design rules:
  * No model is loaded here. Every explainer receives the model object that
    app.py already loaded, so all three methods explain the same weights.
  * All three methods explain the same input: the exact 224x224 tensor the image
    processor produced, converted back to an image.
  * All three methods explain the same quantity: evidence for the FAKE class
    (class 0). The existing Grad-CAM already targets FAKE. SHAP and LIME explain
    FAKE log-odds (logit_fake - logit_real), because probabilities saturate near
    100% and would flatten the maps.
  * A lock serialises model use, so SHAP/LIME batches never overlap with
    Grad-CAM's forward/backward hooks on the shared model.
"""

import io
import time
import base64
import threading
import contextlib

import numpy as np
import torch
import cv2
from PIL import Image

FAKE_CLASS = 0  # id2label: {0: Fake, 1: Real}


# ----------------------------------------------------------------------
# Shared predictor around the already-loaded model
# ----------------------------------------------------------------------
class ModelPredictor:
    def __init__(self, model, processor, device, lock=None, batch_size=32):
        self.model = model
        self.processor = processor
        self.device = device
        self.lock = lock or threading.RLock()  # must be re-entrant: callers may already hold it
        self.batch_size = batch_size
        # Exactly the processor's rescale + normalisation (resize is done once in prepare()).
        self.rescale = float(getattr(processor, "rescale_factor", 1 / 255))
        self.mean = np.array(processor.image_mean, np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(processor.image_std, np.float32).reshape(1, 3, 1, 1)

    def processor_tensor(self, pil_image):
        """The exact pixel_values the main /predict pipeline feeds the model."""
        return self.processor(images=pil_image.convert("RGB"), return_tensors="pt")["pixel_values"]

    def prepare(self, pil_image):
        """224x224 uint8 RGB image reconstructed from the processor's tensor."""
        pv = self.processor_tensor(pil_image)[0].numpy()  # (3, H, W), normalised
        img = (pv * self.std[0] + self.mean[0]) / self.rescale
        return np.clip(np.round(img), 0, 255).astype(np.uint8).transpose(1, 2, 0)

    @torch.no_grad()
    def logits(self, images):
        """images: (N, H, W, 3) array in 0-255 (any float/uint8 dtype). Returns (N, 2) logits."""
        images = np.asarray(images, np.float32)
        if images.ndim == 3:
            images = images[None]
        out = []
        for i in range(0, len(images), self.batch_size):
            x = images[i:i + self.batch_size].transpose(0, 3, 1, 2)
            x = (x * self.rescale - self.mean) / self.std
            t = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
            with self.lock:  # never overlap with Grad-CAM hooks on the shared model
                out.append(self.model(pixel_values=t).logits.float().cpu().numpy())
        return np.concatenate(out, 0)

    def fake_log_odds(self, images):
        lg = self.logits(images)
        return lg[:, FAKE_CLASS] - lg[:, 1 - FAKE_CLASS]

    def fake_prob(self, images):
        return 1.0 / (1.0 + np.exp(-self.fake_log_odds(images)))


# ----------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------
def to_data_url(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def signed_overlay(base_rgb, signed_map, alpha=0.6, boundaries=None):
    """
    Diverging overlay: red = pushes towards FAKE, blue = pushes towards REAL.
    Colour scale is symmetric around zero (99th percentile of |values|).
    """
    gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    gray = np.repeat(gray[..., None], 3, 2).astype(np.float32)
    m = signed_map.astype(np.float32)
    scale = np.percentile(np.abs(m), 99) + 1e-12
    v = np.clip(m / scale, -1, 1)[..., None]
    red = np.array([220, 40, 40], np.float32)
    blue = np.array([40, 90, 230], np.float32)
    color = np.where(v > 0, red, blue)
    a = alpha * np.abs(v)
    out = (1 - a) * gray + a * color
    if boundaries is not None:
        out[boundaries] = [255, 255, 255]
    return np.clip(out, 0, 255).astype(np.uint8)


def to_grid(m, n=14):
    return cv2.resize(m.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)


def spearman(a, b):
    a, b = np.ravel(a), np.ravel(b)
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def top_overlap(a, b, frac=0.1):
    """IoU of the top-`frac` cells of two maps (by value)."""
    a, b = np.ravel(a), np.ravel(b)
    k = max(1, int(round(frac * len(a))))
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / len(ta | tb)


# ----------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------
def explain_shap(predictor, image224, max_evals=500, seed=0):
    """
    SHAP Partition explainer with an inpainting image masker: hidden pixel blocks
    are filled with OpenCV Telea inpainting. Returns per-pixel attributions of FAKE
    log-odds. By SHAP's additivity property they sum to f(x) - f(fully masked).
    """
    import shap

    np.random.seed(seed)
    masker = shap.maskers.Image("inpaint_telea", image224.shape)

    def f(x):
        return predictor.fake_log_odds(x)[:, None]

    explainer = shap.Explainer(f, masker, output_names=["FAKE log-odds"], seed=seed)
    t = time.time()
    sv = explainer(image224[None].astype(np.float32), max_evals=max_evals, batch_size=predictor.batch_size, silent=True)
    runtime = time.time() - t

    values = np.asarray(sv.values)[0, ..., 0].sum(-1)  # (224, 224): sum over RGB channels
    base = float(np.ravel(sv.base_values)[0])
    fx = float(f(image224[None])[0, 0])
    return {
        "map": values,
        "base_value": base,
        "output": fx,
        "additivity_error": abs(base + float(values.sum()) - fx),
        "max_evals": max_evals,
        "runtime_s": runtime,
    }


# ----------------------------------------------------------------------
# LIME
# ----------------------------------------------------------------------
def explain_lime(predictor, image224, num_samples=500, seed=0):
    """
    LIME over quickshift superpixels. Hidden superpixels are replaced by their mean
    colour (hide_color=None). A weighted ridge regression is fitted to FAKE log-odds
    on the perturbations. Returns one weight per superpixel, painted onto its pixels.
    """
    from lime import lime_image

    # lime 0.2.0.1 always wraps its sampling loop in tqdm and has no switch for it;
    # replace its module-level tqdm with a pass-through so server logs stay clean.
    lime_image.tqdm = lambda iterable, *args, **kwargs: iterable
    from lime.wrappers.scikit_image import SegmentationAlgorithm
    from skimage.segmentation import find_boundaries

    def classifier_fn(images):
        lo = predictor.fake_log_odds(images)
        return np.stack([lo, -lo], 1)  # column 0 = FAKE log-odds

    segmenter = SegmentationAlgorithm("quickshift", kernel_size=4, max_dist=200, ratio=0.2, random_seed=seed)
    explainer = lime_image.LimeImageExplainer(random_state=seed)
    t = time.time()
    exp = explainer.explain_instance(
        image224.astype(np.float64), classifier_fn, labels=(FAKE_CLASS,), top_labels=None,
        hide_color=None, num_samples=num_samples, batch_size=predictor.batch_size,
        segmentation_fn=segmenter, random_seed=seed,
    )
    runtime = time.time() - t

    segs = exp.segments
    weights = dict(exp.local_exp[FAKE_CLASS])
    pixel_map = np.zeros(segs.shape, np.float32)
    for seg_id, w in weights.items():
        pixel_map[segs == seg_id] = w
    top = sorted(weights.items(), key=lambda kv: -abs(kv[1]))[:5]
    top_mask = np.isin(segs, [s for s, _ in top])
    return {
        "map": pixel_map,
        "segments": segs,
        "boundaries": find_boundaries(segs, mode="inner") & top_mask,
        "n_segments": int(len(np.unique(segs))),
        "fit_r2": float(exp.score[FAKE_CLASS]) if isinstance(exp.score, dict) else float(exp.score),
        "intercept": float(exp.intercept[FAKE_CLASS]),
        "output": float(classifier_fn(image224[None])[0, 0]),
        "num_samples": num_samples,
        "runtime_s": runtime,
    }


# ----------------------------------------------------------------------
# Comparison service used by app.py
# ----------------------------------------------------------------------
class XAIComparator:
    """
    Runs CBM, SHAP and LIME for one image using the single shared model.
    The CBM path calls the existing DeepfakeXAIEngine unchanged.
    """

    def __init__(self, model, processor, device, xai_engine, lock):
        self.engine = xai_engine
        self.lock = lock
        self.predictor = ModelPredictor(model, processor, device, lock=lock)

    def _guard(self):
        return self.lock if self.lock is not None else contextlib.nullcontext()

    def baseline(self, pil_image):
        """Classifier output on the exact model input. Every method reports against this."""
        image224 = self.predictor.prepare(pil_image)
        with self._guard():
            pv = self.predictor.processor_tensor(pil_image).to(self.predictor.device)
            with torch.no_grad():
                lg = self.predictor.model(pixel_values=pv).logits.float().cpu().numpy()[0]
            recon_lo = float(self.predictor.fake_log_odds(image224[None])[0])
        lo = float(lg[FAKE_CLASS] - lg[1 - FAKE_CLASS])
        p_fake = 1.0 / (1.0 + np.exp(-lo))
        return {
            "image224": image224,
            "fake_log_odds": lo,
            "fake_prob": p_fake,
            "verdict": "FAKE" if p_fake >= 0.5 else "REAL",
            # how closely the reconstructed 224x224 image used by SHAP/LIME reproduces the model input
            "reconstruction_log_odds_diff": abs(recon_lo - lo),
        }

    def run_cbm(self, pil_image, device):
        t = time.time()
        with self._guard():
            result = self.engine.explain(pil_image, self.predictor.model, self.predictor.processor, device=device)
            pv = self.predictor.processor_tensor(pil_image).to(device)
            relevance, _ = self.engine.compute_gradcam(self.predictor.model, pv, target_class=FAKE_CLASS)
        result["runtime_s"] = time.time() - t
        result["map"] = relevance  # 14x14 non-negative FAKE relevance (same Grad-CAM as the dashboard)
        return result

    def run_shap(self, image224, max_evals=500):
        return explain_shap(self.predictor, image224, max_evals=max_evals)

    def run_lime(self, image224, num_samples=500):
        return explain_lime(self.predictor, image224, num_samples=num_samples)

    @staticmethod
    def face_mask(engine, pil_image):
        """Face region from the CBM's face detector on the original image (or None).
        to_grid() squashes it to the token grid exactly like the processor squashes the image."""
        if engine.analyzer is None:
            return None
        a = engine.analyzer.analyze(pil_image)
        if not a["face_found"]:
            return None
        r = a["regions"]
        return np.clip(r["face_full"] + r["zone_boundary"], 0, 1)

    @staticmethod
    def agreement(maps, face_mask=None):
        """
        maps: {method: 2D map}, positive = evidence for FAKE.
        Every map is compared on the 14x14 token grid using its FAKE-positive part only,
        because Grad-CAM keeps only positive evidence.
        """
        grids = {k: np.maximum(to_grid(v), 0) for k, v in maps.items()}
        names = list(grids)
        pairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = grids[names[i]], grids[names[j]]
                pairs.append({"a": names[i], "b": names[j],
                              "spearman": round(spearman(a, b), 3),
                              "top10_iou": round(top_overlap(a, b), 3)})
        face_share = {}
        if face_mask is not None:
            fm = to_grid(face_mask)
            for k, g in grids.items():
                tot = g.sum()
                face_share[k] = None if tot <= 0 else round(100.0 * float((g * fm).sum() / tot), 1)
        return {"pairs": pairs, "face_share": face_share}
