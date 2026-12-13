"""
eval_cbm.py - Evaluates the trained CBM on the held-out Test split, once.

Reports, separately:
  1. Concept prediction: predicted bottleneck values vs the AUTOMATICALLY DERIVED concept
     targets (MAE, RMSE, R^2, Pearson, Spearman), per concept.
  2. REAL/FAKE classification by the CBM: accuracy, precision, recall, F1, AUC, confusion matrix.
  3. Bottleneck dependence: what happens to the CBM when concept values are shuffled or set.
  4. Context: the same task head on the MEASURED concepts, and the original detector on the
     same Test images (from its own cached logits; the detector is not re-run or altered).
  5. Leakage probe: a linear REAL/FAKE probe trained on the Train embeddings exactly as the
     concept heads see them (after any projection), scored on Test.

Run:  python eval_cbm.py [--weights models/cbm/cbm_heads.pt] [--report models/cbm/eval_report.json]
                         [--plot-prefix cbm_]
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from cbm_model import load_cbm, CONCEPT_IDS, CBM_DIR, CBM_WEIGHTS  # noqa: E402

CACHE_DIR = os.path.join(BASE_DIR, "cbm_cache")
REPORT_PATH = os.path.join(CBM_DIR, "eval_report.json")


def classification_metrics(y, p, thr=0.5):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 roc_auc_score, confusion_matrix)
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_fake": float(precision_score(y, pred, zero_division=0)),
        "recall_fake": float(recall_score(y, pred, zero_division=0)),
        "f1_fake": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y, p)),
        "confusion_matrix": {"labels": ["REAL", "FAKE"], "rows_actual_cols_predicted": cm.tolist()},
    }


def concept_metrics(pred, target, y):
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import roc_auc_score
    out = {}
    for k, cid in enumerate(CONCEPT_IDS):
        m = np.isfinite(target[:, k])
        p, t = pred[m, k].astype(np.float64), target[m, k].astype(np.float64)
        ss_res = float(((t - p) ** 2).sum())
        ss_tot = float(((t - t.mean()) ** 2).sum())
        out[cid] = {
            "n_with_target": int(m.sum()),
            "mae": float(np.abs(t - p).mean()),
            "rmse": float(np.sqrt(((t - p) ** 2).mean())),
            "r2": 1.0 - ss_res / ss_tot,
            "pearson": float(pearsonr(p, t)[0]),
            "spearman": float(spearmanr(p, t)[0]),
            # how well each version of the concept separates REAL/FAKE on its own
            "label_auc_measured": float(roc_auc_score(y[m], t)),
            "label_auc_predicted": float(roc_auc_score(y[m], p)),
        }
    return out


def embedding_label_probe(heads, E_te, y_te, epochs=8, seed=0):
    """Linear REAL/FAKE probe on the standardised embedding the concept heads receive.
    Trained on Train (cached), scored on Test. Measures label information available to the heads."""
    from sklearn.metrics import roc_auc_score
    with open(os.path.join(CACHE_DIR, "Train_index.json")) as f:
        y_tr = np.array(json.load(f)["is_fake"], np.float32)
    E_tr = np.load(os.path.join(CACHE_DIR, "Train_emb.npy"), mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heads = heads.to(device)

    def feats(E):
        e = torch.from_numpy(np.asarray(E, np.float32)).to(device)
        return (heads.project(e) - heads.emb_mean) / heads.emb_std

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    probe = torch.nn.Linear(E_tr.shape[1], 1).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(y_tr)), len(y_tr) // 1024):
            idx = np.sort(idx)
            with torch.no_grad():
                x = feats(E_tr[idx])
            loss = lossf(probe(x).squeeze(1), torch.from_numpy(y_tr[idx]).to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(probe(feats(E_te[i:i + 4096]))).squeeze(1).cpu()
                       for i in range(0, len(E_te), 4096)]).numpy()
    heads.cpu()
    return {"test_auc": float(roc_auc_score(y_te, p)), "test_accuracy": float(np.mean((p >= 0.5) == y_te)),
            "epochs": epochs, "note": "linear probe on the concept heads' input embedding (Train -> Test)"}


def main(weights=CBM_WEIGHTS, report_path=REPORT_PATH, plot_prefix="cbm_"):
    cbm, meta = load_cbm(weights)
    with open(os.path.join(CACHE_DIR, "Test_index.json")) as f:
        y = np.array(json.load(f)["is_fake"], np.int64)
    E = np.asarray(np.load(os.path.join(CACHE_DIR, "Test_emb.npy"), mmap_mode="r"), np.float32)
    T = np.load(os.path.join(CACHE_DIR, "Test_targets.npy"))
    det_logits = np.load(os.path.join(CACHE_DIR, "Test_detector_logits.npy"))
    face = np.load(os.path.join(CACHE_DIR, "Test_features.npz"))["face"]

    with torch.no_grad():
        C, logit = cbm(torch.from_numpy(E))
    C, p_cbm = C.numpy(), torch.sigmoid(logit).numpy()

    report = {"split": "Test", "weights": os.path.relpath(weights, BASE_DIR),
              "leakage_mitigation": meta.get("leakage_mitigation", "none"),
              "concept_label_provenance": meta["concept_label_provenance"],
              "task_head": meta["task_kind"], "n_test": int(len(y)), "n_test_face_found": int(face.sum())}

    # 1. Concept prediction
    report["concept_prediction"] = concept_metrics(C, T, y)

    # 2. CBM classification
    report["cbm_classification"] = classification_metrics(y, p_cbm)
    report["cbm_classification_face_found_only"] = classification_metrics(y[face], p_cbm[face])

    # 3. Bottleneck dependence
    rng = np.random.default_rng(0)
    th = cbm.task_head

    def head_prob(Cx):
        return cbm.predict_from_concepts(Cx)

    from sklearn.metrics import roc_auc_score
    base_auc = roc_auc_score(y, p_cbm)
    dep = {"auc_unchanged": float(base_auc), "per_concept": {}}
    for k, cid in enumerate(CONCEPT_IDS):
        Cs = C.copy(); Cs[:, k] = rng.permutation(Cs[:, k])
        lo, hi = C.copy(), C.copy(); lo[:, k] = 0.0; hi[:, k] = 100.0
        dep["per_concept"][cid] = {
            "auc_with_this_concept_shuffled": float(roc_auc_score(y, head_prob(Cs))),
            "mean_fake_prob_change_0_to_100": float((head_prob(hi) - head_prob(lo)).mean()),
        }
    Call = np.stack([rng.permutation(C[:, k]) for k in range(len(CONCEPT_IDS))], 1)
    dep["auc_all_concepts_shuffled"] = float(roc_auc_score(y, head_prob(Call)))
    const = np.repeat(C.mean(0, keepdims=True), len(C), 0)
    dep["distinct_outputs_with_constant_bottleneck"] = int(len(np.unique(np.round(head_prob(const), 8))))
    dep["task_head_input_dim"] = int(next(th.parameters()).shape[1])
    report["bottleneck_dependence"] = dep

    # 4. Context
    full = np.isfinite(T).all(1)
    p_meas = head_prob(np.nan_to_num(T[full]))
    report["task_head_on_measured_concepts"] = classification_metrics(y[full], p_meas)
    report["task_head_on_measured_concepts"]["note"] = ("same trained task head fed the measured concept targets "
                                                       "instead of predicted ones (images with all 5 targets)")
    det_p_fake = torch.softmax(torch.from_numpy(det_logits), 1).numpy()[:, 0]  # detector: class 0 = Fake
    report["original_detector_same_test_images"] = classification_metrics(y, det_p_fake)
    agree = float(np.mean((p_cbm >= 0.5) == (det_p_fake >= 0.5)))
    report["cbm_detector_verdict_agreement"] = agree

    # 5. Label information available to the concept heads
    report["embedding_label_probe"] = embedding_label_probe(cbm.concept_heads, E, y)

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)

    # Plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(BASE_DIR, "plots"), exist_ok=True)
    cm = np.array(report["cbm_classification"]["confusion_matrix"]["rows_actual_cols_predicted"])
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("Predicted (CBM)"); ax.set_ylabel("Actual")
    ax.set_title("CBM - Test confusion matrix")
    fig.tight_layout(); fig.savefig(os.path.join(BASE_DIR, "plots", f"{plot_prefix}test_confusion_matrix.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    sub = rng.choice(len(C), size=min(3000, len(C)), replace=False)
    for k, (cid, ax) in enumerate(zip(CONCEPT_IDS, axes)):
        m = np.isfinite(T[sub, k])
        ax.scatter(T[sub][m, k], C[sub][m, k], s=3, alpha=0.3, color="#3b6ea8")
        ax.plot([0, 100], [0, 100], color="#999", lw=1)
        ax.set_title(f"{cid}  R²={report['concept_prediction'][cid]['r2']:.2f}")
        ax.set_xlabel("measured target"); ax.set_ylabel("CBM predicted" if k == 0 else "")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    fig.suptitle("Concept prediction on Test (automatic targets)")
    fig.tight_layout(); fig.savefig(os.path.join(BASE_DIR, "plots", f"{plot_prefix}concept_fidelity.png"), dpi=110)
    plt.close(fig)

    # Console summary
    print(json.dumps({k: report[k] for k in ("concept_prediction",)}, indent=1))
    for key in ("cbm_classification", "task_head_on_measured_concepts", "original_detector_same_test_images"):
        r = report[key]
        print(f"{key:36s} n={r['n']:5d} acc {r['accuracy']:.4f}  F1(fake) {r['f1_fake']:.4f}  "
              f"F1(macro) {r['f1_macro']:.4f}  AUC {r['auc']:.4f}  CM {r['confusion_matrix']['rows_actual_cols_predicted']}")
    print("bottleneck dependence:", json.dumps(dep, indent=1))
    print("embedding label probe:", report["embedding_label_probe"])
    print(f"Saved {report_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a trained CBM on the Test split.")
    ap.add_argument("--weights", default=CBM_WEIGHTS)
    ap.add_argument("--report", default=REPORT_PATH)
    ap.add_argument("--plot-prefix", default="cbm_")
    args = ap.parse_args()
    main(args.weights, args.report, args.plot_prefix)
