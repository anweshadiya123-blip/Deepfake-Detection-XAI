"""
plot_cbm_curves.py - Loss and accuracy curves for a trained CBM.

  * Loss curves come straight from train_log.json (logged during train_cbm.py).
  * The task head's per-epoch ACCURACY was not logged during training, so its training is
    replayed: same frozen concept heads, same seed, same code path as train_cbm.py. The
    replayed losses are compared with the logged ones; the accuracy curve is only drawn if
    they match, so it describes the saved model's actual training run.
  * The concept heads are regression heads (0-100 scores), so they have an MSE curve, not
    an accuracy curve.

Run:  python plot_cbm_curves.py [--weights models/cbm/cbm_heads.pt] [--log models/cbm/train_log.json]
                                [--plot-prefix cbm_]
Writes plots/<prefix>loss_curve.png and plots/<prefix>accuracy_curve.png.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from cbm_model import load_cbm, TaskHead, CBM_DIR, CBM_WEIGHTS  # noqa: E402
import train_cbm as T  # noqa: E402

MATCH_TOL = 1e-4  # max |replayed - logged| loss for the replay to count as the same run


def replay_task_head(kind, C_tr, y_tr, C_va, y_va, device):
    """Identical to train_cbm.train_task_head, plus per-epoch accuracy."""
    hp = T.HP["task"]
    torch.manual_seed(T.SEED)
    rng = np.random.default_rng(T.SEED)
    head = TaskHead(kind, hidden=hp["mlp_hidden"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    lossf = nn.BCEWithLogitsLoss()
    Ct, yt = torch.from_numpy(C_tr).to(device), torch.from_numpy(y_tr).to(device)
    Cv, yv = torch.from_numpy(C_va).to(device), torch.from_numpy(y_va).to(device)
    best, bad, hist = np.inf, 0, []
    for ep in range(hp["max_epochs"]):
        head.train()
        for idx in T.batches(len(Ct), hp["batch_size"], True, rng):
            loss = lossf(head(Ct[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            lt, lv = head(Ct), head(Cv)
            hist.append({"epoch": ep + 1,
                         "train_loss": lossf(lt, yt).item(), "val_loss": lossf(lv, yv).item(),
                         "train_acc": ((lt >= 0).float() == yt).float().mean().item(),
                         "val_acc": ((lv >= 0).float() == yv).float().mean().item()})
        vl = hist[-1]["val_loss"]
        if vl < best - 1e-6:
            best, bad = vl, 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    return hist


def main(weights, log_path, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(log_path) as f:
        log = json.load(f)
    hist = log["history"]
    kind = log["meta"]["task_kind"]
    variant = {"none": "unmitigated", "remove-detector-direction": "mitigated: detector direction removed"}.get(
        log["meta"].get("leakage_mitigation", "none"), log["meta"].get("leakage_mitigation"))
    concept = [h for h in hist if h["stage"] == "concept"]
    task_logged = [h for h in hist if h["stage"] == f"task_{kind}"]

    # ---- replay the selected task head to obtain per-epoch accuracy ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cbm, _ = load_cbm(weights)
    E_tr, _, y_tr = T.load_split("Train")
    E_va, _, y_va = T.load_split("Validation")
    heads = cbm.concept_heads.to(device)
    C_tr = T.predict_concepts(heads, E_tr, device)
    C_va = T.predict_concepts(heads, E_va, device)
    del E_tr, E_va
    replay = replay_task_head(kind, C_tr, y_tr, C_va, y_va, device)

    n = min(len(replay), len(task_logged))
    diff = max(max(abs(r["train_loss"] - l["train_loss"]), abs(r["val_loss"] - l["val_loss"]))
               for r, l in zip(replay[:n], task_logged[:n]))
    same_len = len(replay) == len(task_logged)
    matched = same_len and diff <= MATCH_TOL
    print(f"Replay of task head ({kind}): {len(replay)} epochs vs {len(task_logged)} logged; "
          f"max loss difference {diff:.2e} -> {'MATCHES' if matched else 'DOES NOT MATCH'} the logged run")

    os.makedirs(os.path.join(BASE_DIR, "plots"), exist_ok=True)
    best_c = min(concept, key=lambda h: h["val_loss"])["epoch"]
    best_t = min(task_logged, key=lambda h: h["val_loss"])["epoch"]

    # ---- loss curves (logged values) ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.plot([h["epoch"] for h in concept], [h["train_loss"] for h in concept], label="train", color="#3b6ea8")
    ax.plot([h["epoch"] for h in concept], [h["val_loss"] for h in concept], label="validation", color="#d9822b")
    ax.axvline(best_c, color="#888", ls="--", lw=1, label=f"kept (epoch {best_c})")
    ax.set_title("Stage 1: concept heads (masked MSE, 0–1 scale)")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot([h["epoch"] for h in task_logged], [h["train_loss"] for h in task_logged], label="train", color="#3b6ea8")
    ax.plot([h["epoch"] for h in task_logged], [h["val_loss"] for h in task_logged], label="validation", color="#d9822b")
    ax.axvline(best_t, color="#888", ls="--", lw=1, label=f"kept (epoch {best_t})")
    ax.set_title(f"Stage 2: task head ({kind}) on predicted concepts (BCE)")
    ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss"); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(f"CBM training loss ({variant}; logged during train_cbm.py)")
    fig.tight_layout()
    loss_path = os.path.join(BASE_DIR, "plots", f"{prefix}loss_curve.png")
    fig.savefig(loss_path, dpi=120); plt.close(fig)
    print("Saved", loss_path)

    # ---- accuracy curve (replayed; only if it reproduces the logged run) ----
    if not matched:
        print("Accuracy curve NOT written: the replay does not reproduce the logged training run.")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot([h["epoch"] for h in replay], [100 * h["train_acc"] for h in replay], label="train", color="#3b6ea8")
    ax.plot([h["epoch"] for h in replay], [100 * h["val_acc"] for h in replay], label="validation", color="#d9822b")
    ax.axvline(best_t, color="#888", ls="--", lw=1, label=f"kept (epoch {best_t})")
    ax.set_title(f"CBM task head ({kind}) REAL/FAKE accuracy\n({variant})")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    acc_path = os.path.join(BASE_DIR, "plots", f"{prefix}accuracy_curve.png")
    fig.savefig(acc_path, dpi=120); plt.close(fig)
    kept = replay[best_t - 1]
    print(f"Kept epoch {best_t}: train acc {kept['train_acc']:.4f}, validation acc {kept['val_acc']:.4f}")
    print("Saved", acc_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot CBM loss and accuracy curves.")
    ap.add_argument("--weights", default=CBM_WEIGHTS)
    ap.add_argument("--log", default=os.path.join(CBM_DIR, "train_log.json"))
    ap.add_argument("--plot-prefix", default="cbm_")
    args = ap.parse_args()
    main(args.weights, args.log, args.plot_prefix)
