"""
forensic_features.py - Region-grounded, hand-crafted forensic measurements.

A YuNet face detector (OpenCV) gives the face box plus 5 landmarks
(two eye centres, nose tip, two mouth corners). Facial regions are placed from
those landmarks, and classical image statistics are measured inside them.

Every value returned here is a raw measurement of the uploaded pixels. These
values are not probabilities. concept_calibration.py turns them into scores
relative to authentic reference images.

What is NOT measured, and is reported as such in the UI:
  - geometric warping of the face outline
  - iris / pupil shape (irises are only a few pixels wide at this resolution)
  - teeth structure (no teeth segmentation)
"""

import os
import numpy as np
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YUNET_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")

MIN_IOD_PX = 14.0  # below this inter-ocular distance, regions are too small to measure
EPS = 1e-8

# Which raw features make up each concept, with a human-readable label for each.
CONCEPT_FEATURES = {
    "boundary": {
        "b_seam_sharpness": "seam sharpness vs. face interior",
        "b_noise_mismatch": "noise-level mismatch face vs. surroundings",
        "b_chroma_seam": "colour discontinuity along the face outline",
    },
    "eyes": {
        "e_asymmetry": "left/right eye appearance asymmetry",
        "e_specular": "corneal highlight position mismatch",
        "e_sharp_mismatch": "sharpness mismatch between eyes",
        "e_texture": "ocular high-frequency texture vs. face",
    },
    "mouth": {
        "m_lip_edges": "lip-boundary edge strength vs. face",
        "m_texture": "mouth high-frequency texture vs. face",
    },
    "skin": {
        "s_hf_energy": "skin high-frequency energy vs. whole image",
        "s_spectral": "skin high-frequency spectral ratio",
        "s_noise": "skin noise level vs. whole image",
    },
    "lighting": {
        "l_shading_dir": "shading direction face vs. surroundings",
        "l_illuminant": "light-source colour face vs. surroundings",
    },
}

NOT_ANALYZED = {
    "boundary": "geometric warping",
    "eyes": "iris/pupil shape",
    "mouth": "teeth structure",
    "skin": None,
    "lighting": "cast-shadow geometry",
}


class FaceRegionAnalyzer:
    def __init__(self, model_path=YUNET_PATH, score_threshold=0.6):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Face detector model not found at {model_path}. Run download_model.py."
            )
        self.detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 50)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect(self, rgb):
        """Return the largest face as dict(box, landmarks, score), or None."""
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])
        lm = f[4:14].reshape(5, 2).astype(np.float32)
        return {"box": f[0:4].astype(np.float32), "landmarks": lm, "score": float(f[14])}

    # ------------------------------------------------------------------
    # Region geometry (all masks are float32 HxW in [0,1])
    # ------------------------------------------------------------------
    def build_regions(self, shape, face):
        h, w = shape[:2]
        x, y, bw, bh = face["box"]
        eye_a, eye_b, nose, mouth_a, mouth_b = face["landmarks"]
        iod = float(np.linalg.norm(eye_a - eye_b))
        mouth_w = float(np.linalg.norm(mouth_a - mouth_b))
        eye_mid = (eye_a + eye_b) / 2.0
        mouth_mid = (mouth_a + mouth_b) / 2.0

        def blank():
            return np.zeros((h, w), np.float32)

        def ellipse(scale):
            m = blank()
            c = (int(round(x + bw / 2)), int(round(y + bh / 2)))
            ax = (max(1, int(bw / 2 * scale)), max(1, int(bh / 2 * scale)))
            cv2.ellipse(m, c, ax, 0, 0, 360, 1.0, -1)
            return m

        def rect(cx, cy, rw, rh):
            m = blank()
            x0, x1 = int(max(0, cx - rw / 2)), int(min(w, cx + rw / 2))
            y0, y1 = int(max(0, cy - rh / 2)), int(min(h, cy + rh / 2))
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = 1.0
            return m

        def circle(c, r):
            m = blank()
            cv2.circle(m, (int(round(c[0])), int(round(c[1]))), max(1, int(r)), 1.0, -1)
            return m

        # Unit vector pointing "up" the face (perpendicular to the eye line, towards forehead)
        eye_vec = (eye_b - eye_a) / (iod + EPS)
        up = np.array([eye_vec[1], -eye_vec[0]], np.float32)
        if np.dot(up, eye_mid - mouth_mid) < 0:
            up = -up

        face_in = ellipse(0.75)
        face_full = ellipse(1.0)
        band = np.clip(ellipse(1.12) - ellipse(0.88), 0, 1)
        surround = np.clip(ellipse(1.6) - ellipse(1.15), 0, 1)

        eye_side = 0.45 * iod
        eye_patch_a = rect(eye_a[0], eye_a[1], eye_side, eye_side)
        eye_patch_b = rect(eye_b[0], eye_b[1], eye_side, eye_side)

        mouth_patch = rect(mouth_mid[0], mouth_mid[1], 1.4 * mouth_w, 0.75 * mouth_w)

        cheek_a_c = (eye_a + mouth_a) / 2.0 + (eye_a - eye_mid) * 0.35
        cheek_b_c = (eye_b + mouth_b) / 2.0 + (eye_b - eye_mid) * 0.35
        forehead_c = eye_mid + up * 0.55 * iod
        skin = np.clip(
            rect(*cheek_a_c, 0.35 * iod, 0.35 * iod)
            + rect(*cheek_b_c, 0.35 * iod, 0.35 * iod)
            + rect(*forehead_c, 0.7 * iod, 0.28 * iod),
            0, 1,
        ) * face_full

        return {
            "iod": iod,
            "face_inner": face_in,
            "face_full": face_full,
            "band": band,
            "surround": surround,
            "eye_a": eye_patch_a,
            "eye_b": eye_patch_b,
            "eye_a_c": eye_a, "eye_b_c": eye_b, "eye_side": eye_side,
            "mouth": mouth_patch,
            "skin": skin,
            # Larger "zones" used only for model-attention shares / heatmaps
            "zone_eyes": np.clip(circle(eye_a, 0.5 * iod) + circle(eye_b, 0.5 * iod), 0, 1),
            "zone_mouth": rect(mouth_mid[0], mouth_mid[1], 1.8 * mouth_w, 1.0 * mouth_w),
            "zone_boundary": np.clip(ellipse(1.15) - ellipse(0.8), 0, 1),
            "zone_skin": skin,
            "zone_lighting": np.clip(ellipse(1.0) + surround, 0, 1),
        }

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def analyze(self, pil_image):
        """
        Returns dict:
          face_found (bool), reason (str|None), face (detection), regions (dict|None),
          features {name: float}  (only features that could be measured)
        """
        rgb = np.asarray(pil_image.convert("RGB"))
        face = self.detect(rgb)
        if face is None:
            return {"face_found": False, "reason": "No face detected", "face": None, "regions": None, "features": {}}

        regions = self.build_regions(rgb.shape, face)
        if regions["iod"] < MIN_IOD_PX:
            return {"face_found": False, "reason": "Face too small for regional analysis",
                    "face": face, "regions": None, "features": {}}

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        hf = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)          # high-frequency residual
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx ** 2 + gy ** 2)

        def sel(arr, mask):
            return arr[mask > 0.5]

        def ok(mask, n=16):
            return int((mask > 0.5).sum()) >= n

        def var(arr, mask):
            return float(np.var(sel(arr, mask))) if ok(mask) else None

        def mean(arr, mask):
            return float(np.mean(sel(arr, mask))) if ok(mask) else None

        def noise(mask):  # robust noise sigma (MAD of HF residual)
            return float(1.4826 * np.median(np.abs(sel(hf, mask)))) if ok(mask) else None

        def logratio(a, b):
            if a is None or b is None:
                return None
            return float(np.log((a + EPS) / (b + EPS)))

        feats = {}
        R = regions
        whole = np.ones(gray.shape, np.float32)

        # ---------------- Boundary ----------------
        feats["b_seam_sharpness"] = logratio(var(lap, R["band"]), var(lap, R["face_inner"]))
        nr = logratio(noise(R["face_inner"]), noise(R["surround"]))
        feats["b_noise_mismatch"] = abs(nr) if nr is not None else None
        ga = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1) ** 2
        gb = cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., 2], cv2.CV_32F, 0, 1) ** 2
        chroma_grad = np.sqrt(ga + gb)
        inner_and_out = np.clip(R["face_inner"] + R["surround"], 0, 1)
        feats["b_chroma_seam"] = logratio(mean(chroma_grad, R["band"]), mean(chroma_grad, inner_and_out))

        # ---------------- Eyes ----------------
        pa, pb = self._crop(gray, R["eye_a_c"], R["eye_side"]), self._crop(gray, R["eye_b_c"], R["eye_side"])
        if pa is not None and pb is not None:
            pa32 = cv2.resize(pa, (24, 24), interpolation=cv2.INTER_AREA)
            pb32 = cv2.resize(pb, (24, 24), interpolation=cv2.INTER_AREA)[:, ::-1]
            feats["e_asymmetry"] = 1.0 - self._ncc(pa32, pb32)
            ca, cb = self._highlight_pos(pa), self._highlight_pos(pb)
            feats["e_specular"] = float(np.linalg.norm(ca - cb))
            la = float(np.var(cv2.Laplacian(pa, cv2.CV_32F)))
            lb = float(np.var(cv2.Laplacian(pb, cv2.CV_32F)))
            feats["e_sharp_mismatch"] = float(abs(np.log((la + EPS) / (lb + EPS))))
        eyes = np.clip(R["eye_a"] + R["eye_b"], 0, 1)
        feats["e_texture"] = logratio(var(hf, eyes), var(hf, R["face_inner"]))

        # ---------------- Mouth ----------------
        feats["m_lip_edges"] = logratio(mean(grad, R["mouth"]), mean(grad, R["face_inner"]))
        feats["m_texture"] = logratio(var(hf, R["mouth"]), var(hf, R["face_inner"]))

        # ---------------- Skin ----------------
        feats["s_hf_energy"] = logratio(var(hf, R["skin"]), var(hf, whole))
        feats["s_spectral"] = self._skin_spectral_ratio(gray, R["skin"])
        feats["s_noise"] = logratio(noise(R["skin"]), noise(whole))

        # ---------------- Lighting ----------------
        Lc = lab[..., 0] / 255.0
        g_face = self._shading_gradient(Lc, R["face_inner"])
        g_sur = self._shading_gradient(Lc, R["surround"])
        if g_face is not None and g_sur is not None:
            cos = float(np.dot(g_face, g_sur) / (np.linalg.norm(g_face) * np.linalg.norm(g_sur) + EPS))
            feats["l_shading_dir"] = (1.0 - cos) / 2.0
        ia = self._illuminant(rgb, R["face_inner"])
        ib = self._illuminant(rgb, R["surround"])
        if ia is not None and ib is not None:
            c = float(np.dot(ia, ib) / (np.linalg.norm(ia) * np.linalg.norm(ib) + EPS))
            feats["l_illuminant"] = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

        feats = {k: v for k, v in feats.items() if v is not None and np.isfinite(v)}
        return {"face_found": True, "reason": None, "face": face, "regions": regions, "features": feats}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _crop(img, c, side):
        h, w = img.shape[:2]
        half = side / 2.0
        x0, x1 = int(round(c[0] - half)), int(round(c[0] + half))
        y0, y1 = int(round(c[1] - half)), int(round(c[1] + half))
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h or x1 - x0 < 4 or y1 - y0 < 4:
            return None
        return img[y0:y1, x0:x1].copy()

    @staticmethod
    def _ncc(a, b):
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + EPS))

    @staticmethod
    def _highlight_pos(patch):
        """Centroid of the brightest pixels (corneal highlight), relative to patch size."""
        thr = max(np.percentile(patch, 97), 0.9 * patch.max())
        ys, xs = np.nonzero(patch >= thr)
        h, w = patch.shape
        return np.array([xs.mean() / w, ys.mean() / h], np.float32)

    @staticmethod
    def _skin_spectral_ratio(gray, mask):
        """Mean high-frequency spectral energy ratio over the skin patches."""
        n, labels = cv2.connectedComponents((mask > 0.5).astype(np.uint8))
        ratios = []
        for i in range(1, n):
            ys, xs = np.nonzero(labels == i)
            if len(ys) < 64:
                continue
            p = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            p = (p - p.mean()) * np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))
            spec = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
            hh, ww = spec.shape
            yy, xx = np.mgrid[0:hh, 0:ww]
            r = np.sqrt(((yy - hh / 2) / (hh / 2)) ** 2 + ((xx - ww / 2) / (ww / 2)) ** 2)
            total = spec[r > 0.05].sum()
            ratios.append(spec[r > 0.5].sum() / (total + EPS))
        if not ratios:
            return None
        return float(np.log(np.mean(ratios) + EPS))

    @staticmethod
    def _shading_gradient(L, mask):
        """Least-squares plane fit L = a*x + b*y + c in a region; returns (a, b)."""
        ys, xs = np.nonzero(mask > 0.5)
        if len(ys) < 50:
            return None
        A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float32)
        coef, *_ = np.linalg.lstsq(A, L[ys, xs], rcond=None)
        g = coef[:2]
        return g if np.linalg.norm(g) > 1e-6 else None

    @staticmethod
    def _illuminant(rgb, mask):
        """White-patch illuminant estimate: mean RGB of the brightest unsaturated 5% of a region."""
        px = rgb[mask > 0.5].astype(np.float32)
        px = px[px.max(1) < 250]
        if len(px) < 50:
            return None
        lum = px.sum(1)
        top = px[lum >= np.percentile(lum, 95)]
        return top.mean(0) if len(top) else None
