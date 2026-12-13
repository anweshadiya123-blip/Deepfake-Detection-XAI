"""
cbm_model.py - Sequential Concept Bottleneck Model (CBM) built on the FROZEN detector backbone.

    image -> frozen SigLIP vision encoder (the existing detector's, read-only)
          -> 768-d mean-pooled embedding (the same vector the detector's classifier reads)
          -> five concept prediction heads
          -> explicit 5-value concept bottleneck (0-100 each)
          -> task head: REAL / FAKE from the five bottleneck values ONLY

The task head receives nothing but the five concept values, so every CBM prediction
depends on, and only on, the bottleneck.

Optional leakage mitigation ("remove-detector-direction"): before the concept heads, the
embedding's component along the detector's decision direction (classifier row FAKE minus
row REAL, normalised) is projected out, so the concept heads cannot read the detector's
own linear REAL/FAKE score. Other label-correlated directions remain available to them.

Concept targets are AUTOMATICALLY DERIVED from forensic_features.py measurements
(see concept_calibration.py). They are not human-verified annotations.

The detector itself is never modified here: the backbone is used under torch.no_grad(),
its parameters are not passed to any optimiser and nothing is written back to it.
"""

import os
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CBM_DIR = os.path.join(BASE_DIR, "models", "cbm")
CBM_WEIGHTS = os.path.join(CBM_DIR, "cbm_heads.pt")

CONCEPT_IDS = ["boundary", "eyes", "mouth", "skin", "lighting"]
EMBED_DIM = 768
CONCEPT_DECIMALS = 1  # bottleneck values are rounded to this before the task head (see ConceptBottleneckModel)


@torch.no_grad()
def extract_embedding(detector, pixel_values):
    """
    768-d embedding from the detector's frozen vision encoder: mean of the final
    patch tokens, exactly what SiglipForImageClassification feeds its classifier.
    Read-only: no gradients, no parameter changes.
    """
    out = detector.vision_model(pixel_values=pixel_values)
    return out.last_hidden_state.mean(dim=1).float()


class ConceptHeads(nn.Module):
    """One small regression head per concept. Output: concept score in [0, 100]."""

    def __init__(self, in_dim=EMBED_DIM, hidden=128, dropout=0.1):
        super().__init__()
        self.register_buffer("emb_mean", torch.zeros(in_dim))
        self.register_buffer("emb_std", torch.ones(in_dim))
        # unit vector projected out of the embedding before the heads; all zeros = no projection
        self.register_buffer("removed_direction", torch.zeros(in_dim))
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            for _ in CONCEPT_IDS
        ])

    def project(self, emb):
        u = self.removed_direction
        if bool(u.any()):
            emb = emb - (emb @ u).unsqueeze(1) * u
        return emb

    def forward(self, emb):
        z = (self.project(emb) - self.emb_mean) / self.emb_std
        logits = torch.cat([h(z) for h in self.heads], dim=1)  # (N, 5)
        return torch.sigmoid(logits) * 100.0


class TaskHead(nn.Module):
    """REAL/FAKE classifier over the 5 bottleneck values only. Output: FAKE logit."""

    def __init__(self, kind="linear", hidden=32):
        super().__init__()
        self.kind = kind
        n = len(CONCEPT_IDS)
        if kind == "linear":
            self.net = nn.Linear(n, 1)
        elif kind == "mlp":
            self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, 1))
        else:
            raise ValueError(kind)

    def forward(self, concepts):
        return self.net(concepts / 100.0).squeeze(1)


class ConceptBottleneckModel(nn.Module):
    def __init__(self, task_kind="linear"):
        super().__init__()
        self.concept_heads = ConceptHeads()
        self.task_head = TaskHead(task_kind)

    @staticmethod
    def round_bottleneck(concepts):
        """The bottleneck values shown in the UI are rounded to CONCEPT_DECIMALS. The task head
        always reads the rounded values, so the displayed numbers reproduce the output exactly."""
        s = 10.0 ** CONCEPT_DECIMALS
        return torch.round(concepts * s) / s

    def forward(self, emb):
        concepts = self.round_bottleneck(self.concept_heads(emb))
        return concepts, self.task_head(concepts)

    @torch.no_grad()
    def predict_from_concepts(self, concepts):
        """Task head on (possibly human-edited) bottleneck values. concepts: (N, 5) in 0-100."""
        c = torch.as_tensor(np.asarray(concepts, np.float32)).clamp(0.0, 100.0)
        return torch.sigmoid(self.task_head(self.round_bottleneck(c))).numpy()


def detector_decision_direction(checkpoint_path=None, model_dir=None):
    """
    Unit vector of the detector's linear decision in embedding space: classifier weight row
    FAKE (0) minus row REAL (1). Read-only: the checkpoint is memory-mapped and never written.
    """
    from safetensors.torch import load_file
    checkpoint_path = checkpoint_path or os.path.join(BASE_DIR, "best_checkpoint.pt")
    if os.path.exists(checkpoint_path):
        sd = torch.load(checkpoint_path, map_location="cpu", mmap=True)
        sd = sd.get("model_state_dict", sd)
    else:
        sd = load_file(os.path.join(model_dir or os.path.join(BASE_DIR, "deepfake_model"), "model.safetensors"))
    W = sd["classifier.weight"].float()
    d = (W[0] - W[1]).clone()
    return d / d.norm()


def load_cbm(path=CBM_WEIGHTS):
    """Loads the trained heads on CPU (they are tiny). Returns (model, metadata) or raises FileNotFoundError."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Trained CBM not found at {path}. Run build_cbm_dataset.py, then train_cbm.py.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ConceptBottleneckModel(task_kind=ckpt["task_kind"])
    state = dict(ckpt["state_dict"])
    state.setdefault("concept_heads.removed_direction", torch.zeros(EMBED_DIM))  # models saved before mitigation existed
    model.load_state_dict(state)
    model.eval()
    return model, ckpt["meta"]
