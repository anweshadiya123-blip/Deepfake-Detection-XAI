"""
build_cbm_dataset.py - Builds the cached training data for the sequential CBM.

Stages (each is resumable and skips work that is already cached):
  features   : forensic_features.py measurements (14 per image) for every image of
               Dataset/{Train,Validation,Test}. Processed in chunks with a small worker pool.
  embeddings : 768-d embeddings from the existing detector's FROZEN vision encoder
               (deepfake_model/ + best_checkpoint.pt, loaded read-only, torch.no_grad).
               Written straight to disk-backed memmaps to keep RAM use low.
  targets    : concept targets. References are fitted on Train only, then applied
               unchanged to Validation and Test (concept_calibration.py).

All concept targets are AUTOMATICALLY DERIVED weak labels, not human annotations.

Run:  python build_cbm_dataset.py [--stage all|features|embeddings|targets] [--workers 4]
"""

import os
import sys
import glob
import json
import time
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Dataset")
CACHE_DIR = os.path.join(BASE_DIR, "cbm_cache")
SPLITS = ["Train", "Validation", "Test"]
CHUNK = 5000


def list_split(split):
    """Sorted image list with is_fake labels (Fake=1). Order is fixed and shared by every stage."""
    paths, labels = [], []
    for cls, y in (("Real", 0), ("Fake", 1)):
        files = sorted(glob.glob(os.path.join(DATA_DIR, split, cls, "*")))
        paths += [os.path.relpath(p, BASE_DIR) for p in files]
        labels += [y] * len(files)
    return paths, np.array(labels, np.uint8)


def index_path(split):
    return os.path.join(CACHE_DIR, f"{split}_index.json")


def write_index(split):
    paths, labels = list_split(split)
    if os.path.exists(index_path(split)):
        with open(index_path(split)) as f:
            old = json.load(f)
        if old["paths"] != paths:
            raise RuntimeError(f"{split} file list changed since the cache was built; delete cbm_cache/ to rebuild.")
    else:
        with open(index_path(split), "w") as f:
            json.dump({"paths": paths, "is_fake": labels.tolist()}, f)
    return paths, labels


# ----------------------------------------------------------------------
# Stage 1: forensic features
# ----------------------------------------------------------------------
_analyzer = None


def _init_worker():
    global _analyzer
    import cv2
    cv2.setNumThreads(1)
    sys.path.insert(0, BASE_DIR)
    from forensic_features import FaceRegionAnalyzer
    _analyzer = FaceRegionAnalyzer()


def _features_one(rel_path):
    from PIL import Image
    from concept_calibration import FEATURE_NAMES
    row = np.full(len(FEATURE_NAMES), np.nan, np.float32)
    try:
        r = _analyzer.analyze(Image.open(os.path.join(BASE_DIR, rel_path)))
        if r["face_found"]:
            for j, n in enumerate(FEATURE_NAMES):
                if n in r["features"]:
                    row[j] = r["features"][n]
        return row, bool(r["face_found"])
    except Exception:
        return row, False


def stage_features(workers):
    from multiprocessing import Pool
    from concept_calibration import FEATURE_NAMES
    for split in SPLITS:
        out = os.path.join(CACHE_DIR, f"{split}_features.npz")
        if os.path.exists(out):
            print(f"[features] {split}: cached")
            continue
        paths, _ = write_index(split)
        chunk_dir = os.path.join(CACHE_DIR, f"{split}_feature_chunks")
        os.makedirs(chunk_dir, exist_ok=True)
        n_chunks = (len(paths) + CHUNK - 1) // CHUNK
        t0 = time.time()
        with Pool(workers, initializer=_init_worker) as pool:
            for k in range(n_chunks):
                cp = os.path.join(chunk_dir, f"{k:04d}.npz")
                if os.path.exists(cp):
                    continue
                part = paths[k * CHUNK:(k + 1) * CHUNK]
                res = pool.map(_features_one, part, chunksize=32)
                np.savez(cp, F=np.stack([r[0] for r in res]), face=np.array([r[1] for r in res]))
                done = min((k + 1) * CHUNK, len(paths))
                print(f"[features] {split}: {done}/{len(paths)}  ({time.time() - t0:.0f}s)", flush=True)
        F = np.concatenate([np.load(os.path.join(chunk_dir, f"{k:04d}.npz"))["F"] for k in range(n_chunks)])
        face = np.concatenate([np.load(os.path.join(chunk_dir, f"{k:04d}.npz"))["face"] for k in range(n_chunks)])
        assert len(F) == len(paths)
        np.savez(out, F=F, face=face, feature_names=np.array(FEATURE_NAMES))
        for k in range(n_chunks):
            os.remove(os.path.join(chunk_dir, f"{k:04d}.npz"))
        os.rmdir(chunk_dir)
        print(f"[features] {split}: saved {out}  faces found {face.sum()}/{len(face)}")


# ----------------------------------------------------------------------
# Stage 2: frozen-backbone embeddings
# ----------------------------------------------------------------------
class _ImageSet:
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.open(os.path.join(BASE_DIR, self.paths[i])).convert("RGB")
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]


def load_frozen_detector(device):
    """Loads the existing detector exactly as app.py does, read-only, and freezes it."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    model_dir = os.path.join(BASE_DIR, "deepfake_model")
    ckpt_path = os.path.join(BASE_DIR, "best_checkpoint.pt")
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt)
        del ckpt
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval(), processor


def stage_embeddings(batch_size, loader_workers):
    import torch
    from torch.utils.data import DataLoader
    from cbm_model import extract_embedding, EMBED_DIM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = processor = None
    for split in SPLITS:
        out = os.path.join(CACHE_DIR, f"{split}_emb.npy")
        logits_out = os.path.join(CACHE_DIR, f"{split}_detector_logits.npy")
        progress = out + ".progress"
        if os.path.exists(out) and not os.path.exists(progress):
            print(f"[embeddings] {split}: cached")
            continue
        if model is None:
            model, processor = load_frozen_detector(device)
            print(f"[embeddings] detector loaded on {device} (frozen, fp32)")
        paths, _ = write_index(split)
        n = len(paths)
        mode = "r+" if os.path.exists(progress) else "w+"
        emb = np.lib.format.open_memmap(out, mode=mode, dtype=np.float32, shape=(n, EMBED_DIM))
        lg = np.lib.format.open_memmap(logits_out, mode=mode, dtype=np.float32, shape=(n, 2))
        start = int(open(progress).read()) if os.path.exists(progress) else 0
        if start == 0:
            open(progress, "w").write("0")
        loader = DataLoader(_ImageSet(paths[start:], processor), batch_size=batch_size, shuffle=False,
                            num_workers=loader_workers, pin_memory=device.type == "cuda")
        i, t0 = start, time.time()
        for b, pv in enumerate(loader):
            pv = pv.to(device, non_blocking=True)
            e = extract_embedding(model, pv)
            with torch.no_grad():
                logits = model.classifier(e)  # the detector's own head on the same vector
            if i == 0:  # sanity check: the cached vector is exactly the detector's classifier input
                with torch.no_grad():
                    full = model(pixel_values=pv).logits.float()
                assert torch.allclose(full, logits, atol=1e-4), "embedding does not reproduce detector logits"
            emb[i:i + len(e)] = e.cpu().numpy()
            lg[i:i + len(e)] = logits.float().cpu().numpy()
            i += len(e)
            if b % 100 == 0:
                emb.flush(); lg.flush()
                open(progress, "w").write(str(i))
                print(f"[embeddings] {split}: {i}/{n}  ({time.time() - t0:.0f}s)", flush=True)
        emb.flush(); lg.flush()
        del emb, lg
        os.remove(progress)
        print(f"[embeddings] {split}: saved {out}")


# ----------------------------------------------------------------------
# Stage 3: concept targets (references fitted on Train only)
# ----------------------------------------------------------------------
def stage_targets():
    from concept_calibration import fit_targets, TARGETS_PATH
    tr = np.load(os.path.join(CACHE_DIR, "Train_features.npz"))
    with open(index_path("Train")) as f:
        y_tr = np.array(json.load(f)["is_fake"])
    cal = fit_targets(tr["F"], y_tr)
    print(f"[targets] references fitted on Train -> {TARGETS_PATH}")
    for name, m in cal.meta["features"].items():
        print(f"   {name:18s} train AUC {m['train_auc']:.3f}  direction {'+' if m['direction'] > 0 else '-'}")
    for split in SPLITS:
        F = np.load(os.path.join(CACHE_DIR, f"{split}_features.npz"))["F"]
        T = np.concatenate([cal.score_matrix(F[i:i + 20000]) for i in range(0, len(F), 20000)]).astype(np.float32)
        np.save(os.path.join(CACHE_DIR, f"{split}_targets.npy"), T)
        print(f"[targets] {split}: {np.isfinite(T).all(1).sum()}/{len(T)} images with all 5 targets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "features", "embeddings", "targets"])
    ap.add_argument("--workers", type=int, default=4, help="processes for feature extraction (kept small for RAM)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--loader-workers", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    sys.path.insert(0, BASE_DIR)
    if args.stage in ("all", "features"):
        stage_features(args.workers)
    if args.stage in ("all", "embeddings"):
        stage_embeddings(args.batch_size, args.loader_workers)
    if args.stage in ("all", "targets"):
        stage_targets()
