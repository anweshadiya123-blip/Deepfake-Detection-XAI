# DeepGuard: Deepfake Detection with Explainable AI

DeepGuard is a Flask web application that classifies a face image as **real** or **fake** and explains the decision. It contains two models:

- **The detector** (primary): a fine-tuned SigLIP Vision Transformer. Its verdict is the one shown at the top of every report.
- **A Concept Bottleneck Model (CBM)** (additional, interpretable by design): a separately trained model that predicts five forensic concepts from the detector's *frozen* image encoder and makes its own REAL/FAKE prediction **from those five values only**.

The detector is explained with **Grad-CAM**, **SHAP** and **LIME**, and a comparison page shows them side by side with the CBM's concepts.

---

## Key Features

- **Real / fake classification** by the detector, with class probabilities and a confidence score
- **Grad-CAM heatmap** over the 14×14 ViT token grid, showing evidence for the FAKE class
- **Face and landmark detection** (OpenCV YuNet) that places the eye, mouth, skin, face-outline and surrounding regions
- **Region heatmaps**: original image, global saliency, and the boundary, eyes, mouth and skin regions
- **Trained sequential CBM**: five predicted concept values (the bottleneck) and a REAL/FAKE verdict computed only from them, shown next to the automatically measured concept values
- **Human Intervention Studio**: edit the five bottleneck values and see the CBM's task classifier respond; **Reset** restores the predicted values and the original CBM output exactly
- **Spatial leakage analysis**: how much Grad-CAM relevance falls outside the detected face
- **Comparison page** (`/compare`): detector Grad-CAM + CBM, SHAP and LIME, with Spearman correlation, top-10% IoU and each method's share of evidence on the face
- **Scripts** to build the CBM data, train and evaluate it, plus pytest suites for the app, the CBM and the explainers

---

## Technologies Used

| Area | Tools |
|------|-------|
| Detector | PyTorch, Hugging Face Transformers (`SiglipForImageClassification`) |
| CBM | PyTorch (small heads on cached embeddings), NumPy |
| Explainability | Custom Grad-CAM (PyTorch hooks), SHAP, LIME, scikit-image, OpenCV |
| Web app | Flask, Jinja2, HTML/CSS, vanilla JavaScript |
| Evaluation | scikit-learn, SciPy, Matplotlib, Seaborn |
| Testing | pytest |

Base model: [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1), fine-tuned locally into `best_checkpoint.pt`. Labels: `0 = Fake`, `1 = Real`.

---

## Requirements

- Python 3 (the project's `.venv` uses Python 3.14)
- The packages in `requirements.txt`
- Optional: an NVIDIA GPU with CUDA. The app falls back to the CPU; SHAP, LIME and the CBM embedding build are much slower there.

> `requirements.txt` pins Linux CUDA 13 wheels (`nvidia-*`, `cuda-*`, `triton`). On Windows, macOS or CPU-only machines, install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) first, then install the remaining packages without the CUDA-specific lines.

---

## Installation

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd "Deepfake detection system"
   ```

2. **Create and activate a virtual environment** (skip this if `.venv` already exists)

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Download the base model and face detector**

   ```bash
   python download_model.py
   ```

5. **Add the dataset** (needed for training, the CBM build, evaluation and tests). Folder names are the class labels:

   ```
   Dataset/
   ├── Train/       Fake/  Real/
   ├── Validation/  Fake/  Real/
   └── Test/        Fake/  Real/
   ```

---

## Running the Application

```bash
python app.py
```

Open **http://127.0.0.1:5001** (set `PORT` to change it).

- If `best_checkpoint.pt` is in the project root, the detector loads those fine-tuned weights; otherwise it uses `deepfake_model/`.
- The CBM loads from `models/cbm/cbm_heads.pt` and `models/cbm/concept_targets.npz`. If they are missing, the app still runs: the detector, Grad-CAM, heatmaps, leakage, SHAP and LIME work, and the CBM panel and Intervention Studio stay disabled until the CBM is built and trained (see below).

### Pages and endpoints

| Route | Purpose |
|-------|---------|
| `/` | Upload an image; view the detector verdict, heatmaps, CBM concepts, leakage and the Intervention Studio |
| `/predict` (POST) | Detector prediction, Grad-CAM pipeline and CBM forward pass |
| `/intervene` (POST) | Runs the CBM's task head on five submitted bottleneck values (all five are required) |
| `/compare` | Detector Grad-CAM + CBM vs SHAP vs LIME |
| `/api/explain/<cbm\|shap\|lime>` (POST) | Runs one explanation method on a cached image |
| `/api/agreement` (POST) | Agreement metrics between the methods that have been run |

### Building, training and evaluating the CBM

```bash
python build_cbm_dataset.py   # forensic features + frozen-detector embeddings + concept targets (cached)
python train_cbm.py           # concept heads, then task head; writes models/cbm/cbm_heads.pt
python eval_cbm.py            # Test-set evaluation; writes models/cbm/eval_report.json and plots/cbm_*.png
```

- `build_cbm_dataset.py` is resumable and processes images in chunks with a small worker pool (`--workers 4` by default). It writes about 0.6 GB to `cbm_cache/` (git-ignored). On the development machine (RTX 3050 Laptop GPU), feature extraction took about 33 minutes and the embedding pass about 41 minutes for all 190,335 images.
- `train_cbm.py` trains only small heads on the cached vectors (about 1–1.5 minutes). Options: `--mitigation remove-detector-direction` and `--out-dir`.
- `eval_cbm.py` options: `--weights`, `--report`, `--plot-prefix`.

### Other scripts and tests

```bash
python train2.py          # fine-tune the detector (Dataset/Train, Dataset/Validation)
python test_dataset.py    # evaluate the detector on Dataset/Test
python testgpu.py         # check whether CUDA is available
pytest test_app_e2e.py test_cbm.py test_explainers.py
```

---

## How It Works

### Detector

The image is resized and normalised to 224×224 by the Hugging Face image processor and classified by the SigLIP model. Softmax gives P(FAKE) and P(REAL); the higher one is the verdict. `train2.py` used AdamW (learning rate 5e-5), batch size 32, up to 10 epochs, a linear schedule with 10% warmup, gradient clipping, mixed precision and early stopping on validation loss (patience 3).

### Sequential Concept Bottleneck Model

```
image ─► detector's SigLIP encoder (frozen, read-only)
      ─► 768-d mean-pooled embedding (the exact vector the detector's classifier reads)
      ─► 5 concept heads (one 768→128→1 MLP each, output 0–100)
      ─► bottleneck: [boundary, eyes, mouth, skin, lighting]
      ─► task head (5 → 32 → 32 → 1 MLP) ─► P(FAKE)
```

- **Frozen backbone.** The detector's encoder runs under `torch.no_grad()`; its weights are never passed to an optimiser and never written.
- **Only the bottleneck reaches the task head.** Its input is exactly five numbers. Bottleneck values are rounded to 0.1 before the task head, so the values shown on the sliders reproduce the output exactly.
- **Sequential training** (`train_cbm.py`):
  1. Concept heads are trained to predict the concept targets (masked MSE; the REAL/FAKE label is not used).
  2. With the concept heads frozen, a task head is trained on the *predicted* bottleneck values of the Train split. A linear and an MLP task head are both trained; the one with the higher Validation AUC is kept (the MLP: 0.818 vs 0.781).
- **Splits.** Train for fitting, Validation for early stopping and model selection, Test only for the final evaluation.

### Concept targets: automatically derived, not human annotations

The dataset contains no concept annotations. The concept targets are **weak labels computed automatically** from the image pixels:

1. `forensic_features.py` detects the face and five landmarks (YuNet), places regions, and measures 14 classical image statistics:

   | Concept | Measured | Not analysed |
   |---------|----------|--------------|
   | Boundary | Seam sharpness, noise mismatch, colour discontinuity along the outline | Geometric warping |
   | Eyes | Left/right asymmetry, corneal highlight mismatch, sharpness mismatch, ocular texture | Iris/pupil shape |
   | Mouth | Lip-boundary edge strength, mouth texture vs. face | Teeth structure |
   | Skin | High-frequency energy, FFT high-frequency ratio, noise level | — |
   | Lighting | Shading direction and light-source colour, face vs. surroundings | Cast-shadow geometry |

2. `concept_calibration.py` turns each measurement into a percentile against **authentic Train images only**, combines them per concept (weighted by each feature's Train AUC), and ranks the result against authentic Train faces again. A score of 90 means "more unusual than 90% of authentic training faces"; **SUSPICIOUS** is ≥ 90. Validation and Test are scored with the Train references, never refitted.

A face was found in 138,971 / 140,002 Train, 38,874 / 39,428 Validation and 10,374 / 10,905 Test images. Images without a face have no targets and are skipped in the concept loss, but the CBM still predicts concepts for them. The individual features are weak: their Train AUCs range from 0.507 to 0.638.

The concept names describe what the statistics are meant to capture. They are not evidence that a region was manipulated.

### Grad-CAM, region heatmaps and spatial leakage

Hooks on the detector's final encoder layer record activations and gradients of the FAKE logit. Each of the 196 tokens gets `ReLU(Σ activation × gradient)`, normalised and drawn as an overlay, globally and inside each facial region. *Spatial leakage* is the share of Grad-CAM relevance outside the detected face (low < 18%, moderate 18–32%, elevated ≥ 32%). *CBM–detector agreement* is `100% − |P(FAKE) detector − P(FAKE) CBM|`.

### SHAP and LIME

Both explain the detector's **FAKE log-odds** on the exact 224×224 input it receives, using the single loaded model.

- **SHAP:** `shap.Explainer` (Partition) with an OpenCV-inpainting image masker; attributions add up to `f(x) − f(fully masked)`.
- **LIME:** quickshift superpixels, mean-colour masking, weighted ridge surrogate, fixed seed.
- **Agreement** on `/compare`: Spearman correlation, top-10% IoU on the 14×14 grid, and each method's share of evidence on the face.

---

## Evaluation Results (Test split, 10,905 images)

All numbers come from `models/cbm/eval_report.json` and `models/cbm/variants/*/eval_report.json`, produced by `eval_cbm.py`. Test was not used for training or model selection.

### REAL/FAKE classification

| Model | Accuracy | F1 (FAKE) | F1 (macro) | AUC | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| Detector (context) | 0.9392 | 0.9409 | 0.9391 | 0.9878 | [[4960, 453], [210, 5282]] |
| **CBM** (deployed) | 0.6909 | 0.6793 | 0.6905 | 0.7672 | [[3964, 1449], [1922, 3570]] |
| CBM, mitigated variant | 0.6547 | 0.6508 | 0.6547 | 0.7225 | [[3632, 1781], [1984, 3508]] |

The detector row comes from its own fp32 outputs on the same Test images, cached during the embedding pass. `test_dataset.py` uses mixed precision, so its figures may differ slightly. The CBM and the detector give the same verdict on 69.6% of Test images.

### Concept prediction (predicted value vs. automatic target, 10,374 images with a face)

| Concept | R² | MAE | Spearman | AUC of measured concept | AUC of predicted concept |
|---|---|---|---|---|---|
| Boundary | 0.308 | 19.38 | 0.538 | 0.516 | 0.596 |
| Eyes | 0.120 | 22.64 | 0.356 | 0.528 | 0.618 |
| Mouth | 0.350 | 18.05 | 0.591 | 0.616 | 0.732 |
| Skin | 0.484 | 16.40 | 0.687 | 0.542 | 0.570 |
| Lighting | 0.418 | 17.59 | 0.636 | 0.514 | 0.498 |

The two AUC columns measure how well each version of the concept, on its own, separates REAL from FAKE (0.5 = chance).

### The prediction depends on the bottleneck

- Shuffling all five concepts across images drops the CBM's AUC from 0.767 to 0.503 (chance). Shuffling only mouth drops it to 0.628, and only boundary to 0.710.
- Moving one concept from 0 to 100 changes the mean P(FAKE) by: mouth +0.73, eyes +0.48, boundary +0.30, skin +0.15, lighting −0.25. The directions are learned, so higher does not always mean more fake.

### Concept leakage

- **Predicted concepts carry more REAL/FAKE information than the measured ones.** AUC rises from measured to predicted by +0.08 (boundary), +0.09 (eyes) and +0.12 (mouth).
- **The same task head scores AUC 0.595 when fed the measured concepts**, against 0.767 with its own predicted concepts.
- **Interpretation:** the concept heads read the frozen detector embedding, which was trained to separate real from fake. A linear probe on that embedding reaches a Test AUC of 0.988. Part of what the bottleneck carries is therefore detector-like evidence under concept names, not the measured forensic statistics.

### Leakage mitigation experiment: detector decision direction removed

`train_cbm.py --mitigation remove-detector-direction` projects the detector's decision direction (classifier row FAKE minus row REAL, normalised) out of the embedding before the concept heads. The detector itself is not changed. The result is stored in `models/cbm/variants/detector_direction_removed/`.

| Concept | R² before → after | AUC of predicted concept, before → after (measured concept) |
|---|---|---|
| Boundary | 0.308 → 0.311 | 0.596 → 0.502 (0.516) |
| Eyes | 0.120 → 0.127 | 0.618 → 0.531 (0.528) |
| Mouth | 0.350 → 0.367 | 0.732 → 0.685 (0.616) |
| Skin | 0.484 → 0.472 | 0.570 → 0.621 (0.542) |
| Lighting | 0.418 → 0.433 | 0.498 → 0.521 (0.514) |

| | Before | After |
|---|---|---|
| CBM Test AUC / accuracy | 0.767 / 0.691 | 0.723 / 0.655 |
| Task head on measured concepts, AUC | 0.595 | 0.551 |
| Linear probe AUC on the concept heads' input | 0.988 | 0.988 |

A re-run of the unmitigated training with the same code gave a CBM Test AUC of 0.769 and R² within 0.002 of the values above. Differences of that size are run-to-run variation.

**Findings:**

- The mitigation **removed the excess REAL/FAKE signal from boundary and eyes**: their predicted AUCs now match their measured AUCs.
- It **did not remove leakage overall**. Mouth still exceeds its measured AUC, and skin now exceeds it by more than before (+0.08 instead of +0.03). The signal moved between concepts.
- **The embedding the heads see still separates REAL from FAKE almost perfectly** (probe AUC 0.988 both before and after). Removing one direction leaves the label information in the other 767 dimensions.
- **Concept fidelity changed only slightly**: R² rose by 0.003–0.017 for four concepts and fell by 0.012 for skin.
- **CBM classification got worse** (AUC −0.045).

Because the evaluation does not show an overall reduction in leakage, the app keeps the **unmitigated CBM** (`models/cbm/cbm_heads.pt`). Both variants are kept in `models/cbm/variants/`.

---

## Limitations

- **No human concept labels.** Concept targets are automatic image statistics. They have weak REAL/FAKE signal on this dataset, and some named aspects (teeth, iris shape, warping, cast shadows) are not measured at all.
- **The CBM is much weaker than the detector** (Test AUC 0.767 vs 0.988) and is not a replacement for it.
- **Concept leakage.** Predicted concept values partly encode the detector's evidence (see above), and the tested mitigation did not remove it. Treat CBM concept values as "what the CBM routes its decision through", not as verified forensic findings.
- **Concept fidelity is moderate to low** (R² 0.12–0.48). The eyes concept is the weakest.
- **Intervention results show the CBM's learned response**, not ground-truth causal effects on the image. They never change the detector's output.
- **SHAP and LIME** evaluate the detector on masked images it never saw in training, and different methods often disagree.
- **Unknown fake generation method.** The dataset gives no information about how the fakes were made, so concepts such as blending seams may not apply to them.

---

## Project Structure

```
Deepfake detection system/
├── app.py                   # Flask app: detector loading and routes
├── xai_engine.py            # Grad-CAM, CBM forward pass, concepts, leakage, intervention
├── cbm_model.py             # CBM architecture, frozen-embedding extractor, loader
├── build_cbm_dataset.py     # Features, embeddings and concept targets -> cbm_cache/
├── train_cbm.py             # Sequential CBM training (optional leakage mitigation)
├── eval_cbm.py              # Test-set evaluation of a CBM
├── concept_calibration.py   # Automatic concept targets (references fitted on Train)
├── forensic_features.py     # YuNet face/landmark detection and regional measurements
├── explainers.py            # SHAP, LIME and the comparison service
├── dataset1.py              # PyTorch Dataset for class-named folders
├── train2.py                # Detector fine-tuning
├── test_dataset.py          # Detector Test-set evaluation
├── test_app_e2e.py          # Route tests (detector; CBM intervention when trained)
├── test_cbm.py              # CBM tests: bottleneck dependence, reset, detector untouched
├── test_explainers.py       # SHAP / LIME / comparison tests
├── download_model.py        # Downloads the base model and the YuNet detector
├── testgpu.py               # CUDA availability check
├── templates/               # intro.html (dashboard), compare.html
├── static/                  # css/, js/ (intro.js: heatmaps + Intervention Studio; compare.js)
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   ├── concept_calibration.npz        # legacy post-hoc calibration (no longer loaded)
│   └── cbm/
│       ├── cbm_heads.pt               # deployed CBM (unmitigated)
│       ├── concept_targets.npz        # Train-split concept references
│       ├── eval_report.json, train_log.json
│       └── variants/{unmitigated, detector_direction_removed}/
├── plots/                   # Detector training plots and cbm_*.png evaluation plots
├── cbm_cache/               # Cached features/embeddings (git-ignored)
├── deepfake_model/          # Base model files (not committed)
├── Dataset/                 # Images (not committed)
└── best_checkpoint.pt       # Fine-tuned detector weights (not committed)
```

`.gitignore` excludes `*.json`, so the evaluation reports and training logs stay local unless you add them explicitly.

---

## Further Reading

[`PROJECT_EXPLANATION_GUIDE.md`](PROJECT_EXPLANATION_GUIDE.md) has a longer technical walkthrough of the detector, the trained CBM and the explanation methods, plus presentation notes and common questions.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
