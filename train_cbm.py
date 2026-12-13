"""
train_cbm.py - Sequential training of the Concept Bottleneck Model on cached embeddings.

  Stage 1  concept heads : frozen-backbone embedding -> 5 concept scores
                           supervised by the AUTOMATICALLY DERIVED concept targets
                           (masked MSE; images without a target for a concept are skipped
                           for that concept). The REAL/FAKE label is NOT used here.
  Stage 2  task head     : trained on the PREDICTED (frozen, rounded) bottleneck values of
                           Train only. A linear and a small MLP head are both trained; the one
                           with the higher Validation AUC is kept.

Splits: Train = fitting, Validation = early stopping and model selection, Test = untouched
(evaluated once by eval_cbm.py). Requires build_cbm_dataset.py to have run.

Leakage mitigation (optional): --mitigation remove-detector-direction projects the
detector's decision direction out of the embedding before the concept heads (cbm_model.py).

Run:  python train_cbm.py [--mitigation none|remove-detector-direction] [--out-dir models/cbm]
"""

import os
import sys
import json
import time
import argparse
import hashlib
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from cbm_model import (ConceptBottleneckModel, ConceptHeads, TaskHead, CONCEPT_IDS, CBM_DIR,  # noqa: E402
                       detector_decision_direction)
from concept_calibration import LABEL_PROVENANCE, SUSPICIOUS_THRESHOLD  # noqa: E402

CACHE_DIR = os.path.join(BASE_DIR, "cbm_cache")
SEED = 0
HP = {
    "concept": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 512, "max_epochs": 40, "patience": 5,
                "hidden": 128, "dropout": 0.1},
    "task": {"lr": 3e-3, "weight_decay": 0.0, "batch_size": 1024, "max_epochs": 60, "patience": 6,
             "mlp_hidden": 32},
}


def load_split(split):
    with open(os.path.join(CACHE_DIR, f"{split}_index.json")) as f:
        y = np.array(json.load(f)["is_fake"], np.float32)
    emb = np.load(os.path.join(CACHE_DIR, f"{split}_emb.npy"), mmap_mode="r")
    T = np.load(os.path.join(CACHE_DIR, f"{split}_targets.npy"))
    assert len(emb) == len(y) == len(T)
    return np.asarray(emb, np.float32), T.astype(np.float32), y


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def masked_mse(pred, target):
    """pred, target in 0-100; NaN targets are ignored. Loss on the 0-1 scale."""
    mask = torch.isfinite(target)
    diff = (pred - torch.nan_to_num(target)) / 100.0
    return (diff[mask] ** 2).mean() if mask.any() else pred.sum() * 0.0


@torch.no_grad()
def predict_concepts(heads, E, device, bs=4096):
    heads.eval()
    out = [ConceptBottleneckModel.round_bottleneck(heads(torch.from_numpy(E[i:i + bs]).to(device))).cpu()
           for i in range(0, len(E), bs)]
    return torch.cat(out).numpy()


def train_concept_heads(E_tr, T_tr, E_va, T_va, device, log, removed_direction=None):
    hp = HP["concept"]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    heads = ConceptHeads(hidden=hp["hidden"], dropout=hp["dropout"])
    if removed_direction is not None:
        heads.removed_direction.copy_(removed_direction)
    # standardisation statistics of the (projected) Train embeddings, computed in chunks
    with torch.no_grad():
        n, s1, s2 = 0, torch.zeros(E_tr.shape[1], dtype=torch.float64), torch.zeros(E_tr.shape[1], dtype=torch.float64)
        for i in range(0, len(E_tr), 20000):
            e = heads.project(torch.from_numpy(E_tr[i:i + 20000])).double()
            n, s1, s2 = n + len(e), s1 + e.sum(0), s2 + (e ** 2).sum(0)
        mean = s1 / n
        heads.emb_mean.copy_(mean.float())
        heads.emb_std.copy_((s2 / n - mean ** 2).clamp_min(0).sqrt().float() + 1e-6)
    heads.to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    Tv = torch.from_numpy(T_va).to(device)
    best, best_state, bad = np.inf, None, 0
    for ep in range(hp["max_epochs"]):
        heads.train()
        tot, nb = 0.0, 0
        for idx in batches(len(E_tr), hp["batch_size"], True, rng):
            e = torch.from_numpy(E_tr[idx]).to(device)
            t = torch.from_numpy(T_tr[idx]).to(device)
            loss = masked_mse(heads(e), t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        heads.eval()
        with torch.no_grad():
            pv = torch.cat([heads(torch.from_numpy(E_va[i:i + 4096]).to(device)) for i in range(0, len(E_va), 4096)])
            vloss = masked_mse(pv, Tv).item()
        log.append({"stage": "concept", "epoch": ep + 1, "train_loss": tot / nb, "val_loss": vloss})
        print(f"[concept] epoch {ep + 1:2d}  train MSE {tot / nb:.5f}  val MSE {vloss:.5f}", flush=True)
        if vloss < best - 1e-6:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in heads.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    heads.load_state_dict(best_state)
    return heads.eval(), best


def train_task_head(kind, C_tr, y_tr, C_va, y_va, device, log):
    hp = HP["task"]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    head = TaskHead(kind, hidden=hp["mlp_hidden"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    lossf = nn.BCEWithLogitsLoss()
    Ct, yt = torch.from_numpy(C_tr).to(device), torch.from_numpy(y_tr).to(device)
    Cv, yv = torch.from_numpy(C_va).to(device), torch.from_numpy(y_va).to(device)
    best, best_state, bad = np.inf, None, 0
    for ep in range(hp["max_epochs"]):
        head.train()
        for idx in batches(len(Ct), hp["batch_size"], True, rng):
            loss = lossf(head(Ct[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vl = lossf(head(Cv), yv).item()
            tl = lossf(head(Ct), yt).item()
        log.append({"stage": f"task_{kind}", "epoch": ep + 1, "train_loss": tl, "val_loss": vl})
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        p = torch.sigmoid(head(Cv)).cpu().numpy()
    res = {"val_loss": best, "val_auc": auc(y_va, p), "val_accuracy": float(np.mean((p >= 0.5) == y_va)),
           "epochs": ep + 1}
    print(f"[task:{kind}] val loss {best:.4f}  val AUC {res['val_auc']:.4f}  val acc {res['val_accuracy']:.4f}")
    return head.cpu(), res


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def main(mitigation="none", out_dir=CBM_DIR):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    E_tr, T_tr, y_tr = load_split("Train")
    E_va, T_va, y_va = load_split("Validation")
    print(f"Train {len(y_tr)}  Validation {len(y_va)}  (Test is not loaded here)")
    log = []

    removed = None
    if mitigation == "remove-detector-direction":
        removed = detector_decision_direction()
        print("Mitigation: projecting the detector's decision direction out of the embedding before the concept heads")
    heads, best_c = train_concept_heads(E_tr, T_tr, E_va, T_va, device, log, removed_direction=removed)
    C_tr = predict_concepts(heads, E_tr, device)
    C_va = predict_concepts(heads, E_va, device)

    candidates = {k: train_task_head(k, C_tr, y_tr, C_va, y_va, device, log) for k in ("linear", "mlp")}
    chosen = max(candidates, key=lambda k: candidates[k][1]["val_auc"])
    print(f"Selected task head: {chosen} (higher Validation AUC)")

    cbm = ConceptBottleneckModel(task_kind=chosen)
    cbm.concept_heads.load_state_dict(heads.cpu().state_dict())
    cbm.task_head.load_state_dict(candidates[chosen][0].state_dict())

    meta = {
        "architecture": "frozen detector SigLIP encoder (mean-pooled 768-d) -> 5 concept heads "
                        "-> 5-value bottleneck -> task head (bottleneck only)",
        "training": "sequential (concept heads first, then task head on predicted concepts)",
        "leakage_mitigation": mitigation,
        "concept_ids": CONCEPT_IDS,
        "concept_label_provenance": LABEL_PROVENANCE,
        "suspicious_threshold": SUSPICIOUS_THRESHOLD,
        "task_kind": chosen,
        "task_head_selection": {k: v[1] for k, v in candidates.items()},
        "concept_val_mse_0to1": best_c,
        "hyperparameters": HP,
        "seed": SEED,
        "splits": {"fit": "Train", "selection": "Validation", "evaluation": "Test (eval_cbm.py)"},
        "n": {"Train": int(len(y_tr)), "Validation": int(len(y_va))},
        "detector_checkpoint_sha256": sha256(os.path.join(BASE_DIR, "best_checkpoint.pt")),
        "fake_label": "FAKE = 1 (task head outputs the FAKE logit)",
    }
    os.makedirs(out_dir, exist_ok=True)
    weights = os.path.join(out_dir, "cbm_heads.pt")
    torch.save({"state_dict": cbm.state_dict(), "task_kind": chosen, "meta": meta}, weights)
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump({"meta": meta, "history": log, "runtime_s": time.time() - t0}, f, indent=1)
    print(f"Saved {weights}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the sequential CBM on cached embeddings.")
    ap.add_argument("--mitigation", default="none", choices=["none", "remove-detector-direction"])
    ap.add_argument("--out-dir", default=CBM_DIR, help="where cbm_heads.pt and train_log.json are written")
    args = ap.parse_args()
    main(args.mitigation, args.out_dir)
