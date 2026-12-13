# DeepGuard: Explainable AI (XAI) Deepfake Detection System
## Technical Documentation & Project Presentation Guide

---

## 1. Project Overview

### What is the Project?
**DeepGuard** is an interpretable **deepfake detection system**. It contains two models:

1. **The detector** (primary): a fine-tuned **SigLIP Vision Transformer** (`SiglipForImageClassification`) that classifies a face image as REAL or FAKE.
2. **A trained Concept Bottleneck Model (CBM)** (additional): a separate model that reads the detector's *frozen* image encoder, predicts five forensic concepts, and makes its own REAL/FAKE prediction **from those five values only**.

### Why add explanations?
A detector that only outputs "94% Fake" gives no reasons. DeepGuard adds:

1. **Grad-CAM heatmaps** on the ViT's 14×14 token grid, globally and inside detected facial regions.
2. **SHAP and LIME** explanations of the same detector prediction, with a side-by-side comparison page and agreement metrics.
3. **A concept bottleneck**: five forensic concepts (boundary, eyes, mouth, skin, lighting) through which the CBM routes its decision.
4. **Spatial leakage analysis**: the share of Grad-CAM relevance that falls outside the detected face.
5. **A Human Intervention Studio**: sliders that edit the CBM's five bottleneck values and show how its verdict responds.

The detector's verdict is never changed by the CBM or by interventions.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    A[Input image] --> B[AutoImageProcessor, 224x224]
    B --> C[SigLIP vision encoder]
    C --> D[Mean-pooled 768-d embedding]
    D --> E[Detector classifier]
    E --> F[Detector verdict: FAKE / REAL]

    C --> G[Grad-CAM hooks, final encoder layer]
    G --> H[14x14 token relevance map]

    A --> Y[YuNet face + 5 landmarks]
    Y --> R[Facial regions: boundary band, eyes, mouth, skin, surround]
    R --> H2[Region heatmaps]
    H --> H2
    R --> L[Spatial leakage: relevance outside the face]
    H --> L

    D -. frozen, read-only .-> CH[CBM: 5 concept heads]
    CH --> BN[Bottleneck: 5 concept values 0-100]
    BN --> TH[CBM task head]
    TH --> CV[CBM verdict]
    BN --> IS[Human Intervention Studio]
    IS --> TH

    R --> M[Measured concept values, display only]

    B --> S[SHAP / LIME on detector FAKE log-odds]

    F & H2 & L & BN & CV & M & S --> UI[Flask dashboard + compare page]
```

---

## 3. Core Tech Stack & Libraries

| Technology / Library | Role | Why it was used |
| :--- | :--- | :--- |
| **Python** | Core language | The project's `.venv` uses Python 3.14 |
| **PyTorch (`torch`)** | Deep learning engine | GPU acceleration, forward/backward hooks for Grad-CAM, CBM heads |
| **Hugging Face (`transformers`)** | Model loading | `SiglipForImageClassification` and its image processor |
| **PyTorch AMP (`torch.amp`)** | Mixed precision in `train2.py` | `autocast` and `GradScaler` to reduce memory use and speed up training |
| **OpenCV (`cv2`) & PIL** | Computer vision / image I/O | YuNet face detector, image statistics, heatmap overlays |
| **SHAP, LIME, scikit-image** | Model-agnostic explanations | Partition SHAP, LIME superpixels (quickshift) |
| **scikit-learn, SciPy** | Evaluation | Accuracy, F1, AUC, confusion matrices, correlations |
| **Matplotlib & Seaborn** | Visualisations | Training curves, confusion matrices, CBM evaluation plots |
| **Flask & Jinja2** | Web framework | Upload UI, forensic report, JSON APIs for intervention and comparison |

---

## 4. Key Files & Code Walkthrough

### 1. `dataset1.py` — Data Pipeline & Preprocessing
* **Purpose**: Custom PyTorch `Dataset` that crawls class subdirectories (`Fake/`, `Real/`) and applies the Vision Transformer's preprocessing pipeline.
* **Key Code Snippet**:
```python
class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, processor):
        self.root_dir = root_dir
        self.processor = processor
        self.image_paths = []
        self.labels = []
        self.classes = sorted(os.listdir(root_dir))

        for label, class_name in enumerate(self.classes):
            class_path = os.path.join(root_dir, class_name)
            for img_name in os.listdir(class_path):
                self.image_paths.append(os.path.join(class_path, img_name))
                self.labels.append(label)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        # Preprocessor normalizes (mean/std) and resizes to 224x224
        inputs = self.processor(images=image, return_tensors="pt")
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(self.labels[idx])
        }
```
* **Explanation Point**: The Hugging Face `AutoImageProcessor` handles standardizing input images to 224×224 pixels with appropriate RGB normalization, ensuring consistency with the pre-trained weights.

---

### 2. `train2.py` — Fine-Tuning & Optimization Engine
* **Purpose**: Handles transfer learning, training loops, validation, metric logging, and early stopping.
* **Key Techniques Used**:
  1. **Automatic Mixed Precision (AMP)**: Uses `torch.amp.autocast()` and `GradScaler()` for float16 operations on GPUs without numeric underflow.
  2. **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` prevents exploding gradients in transformer attention layers.
  3. **Linear Warmup Scheduler**: `get_scheduler("linear", ...)` warms up the learning rate for the first 10% of steps before linearly decaying.
  4. **Early Stopping Checkpointing**: Saves `best_checkpoint.pt` based on lowest validation loss to avoid overfitting.
* **Key Code Snippet**:
```python
with autocast(device_type=device.type):
    outputs = model(pixel_values=pixel_values, labels=labels)
    loss = outputs.loss
    logits = outputs.logits

scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
scheduler.step()
```

---

### 3. `forensic_features.py` — Facial Regions & Forensic Measurements
* **Face and landmarks**: OpenCV's **YuNet** detector finds the largest face and five landmarks (two eye centres, nose tip, two mouth corners).
* **Regions** are placed from those landmarks: inner face, a band along the face outline, the surrounding area, eye patches, a mouth patch, and cheek/forehead skin patches.
* **14 classical image statistics** are measured inside the regions:

  | Concept | Measured | Not analysed |
  |---------|----------|--------------|
  | Boundary | Seam sharpness, noise mismatch face vs. surroundings, colour discontinuity along the outline | Geometric warping |
  | Eyes | Left/right asymmetry, corneal highlight mismatch, sharpness mismatch, ocular texture | Iris/pupil shape |
  | Mouth | Lip-boundary edge strength, mouth texture vs. face | Teeth structure |
  | Skin | High-frequency energy, FFT high-frequency ratio, noise level | — |
  | Lighting | Shading direction and light-source colour, face vs. surroundings | Cast-shadow geometry |

---

### 4. `concept_calibration.py` — Automatic Concept Targets
The dataset has **no concept annotations**, so the CBM is trained on **automatically derived weak labels**:

1. Each measurement is converted to a percentile against **authentic Train images only**, oriented so that higher = more like the Train fakes.
2. A concept's raw score is the mean of its feature percentiles, weighted by each feature's Train AUC.
3. The concept score (0–100) is that raw score's percentile among authentic Train faces. A score of 90 means "more unusual than 90% of authentic training faces"; **SUSPICIOUS** is ≥ 90.

Validation and Test are scored with the Train references, never refitted. The individual features are weak signals: their Train AUCs range from 0.507 to 0.638.

> **Important:** these are measurements of image statistics, not human judgements that a region was manipulated.

---

### 5. `cbm_model.py`, `build_cbm_dataset.py`, `train_cbm.py`, `eval_cbm.py` — The Trained CBM

#### Architecture
```
image → detector's SigLIP encoder (frozen) → 768-d mean-pooled embedding
      → 5 concept heads (768→128→1 MLP each, sigmoid × 100)
      → bottleneck [boundary, eyes, mouth, skin, lighting]
      → task head (5→32→32→1 MLP) → P(FAKE)
```
* The embedding is exactly the vector the detector's own classifier reads (checked in code and in tests).
* The detector is used under `torch.no_grad()`, and its weights are never passed to an optimiser.
* **The task head's input is exactly five numbers**, so every CBM prediction goes through the bottleneck. Bottleneck values are rounded to 0.1 before the task head, so the values shown on the sliders reproduce the output exactly.

#### Data build (`build_cbm_dataset.py`)
1. Forensic features for all 190,335 images, in resumable chunks with a small worker pool. A face was found in 138,971 / 140,002 Train, 38,874 / 39,428 Validation and 10,374 / 10,905 Test images.
2. Frozen-detector embeddings for every image, written to disk-backed arrays in `cbm_cache/`.
3. Concept targets, with references fitted on Train only.

#### Sequential training (`train_cbm.py`)
1. **Concept heads** learn to predict the concept targets (masked MSE; images without a face are skipped for the concept loss). The REAL/FAKE label is not used in this stage.
2. **Task head**: with the concept heads frozen, a linear and an MLP task head are trained on the *predicted* bottleneck values of Train. The one with the higher Validation AUC is kept: the MLP, at 0.818 vs 0.781.
3. Splits: Train for fitting, Validation for early stopping and model selection, Test only in `eval_cbm.py`.

Training takes about 1–1.5 minutes because only small heads are trained on cached vectors.

---

### 6. `xai_engine.py` — Explanation Engine

#### A. Vision Transformer Grad-CAM (`compute_gradcam`)
* Standard Grad-CAM was designed for CNN feature maps ($C \times H \times W$). SigLIP operates on patch tokens ($196 \times 768$).
* **How it works**:
  1. Registers forward and full-backward hooks on the final encoder layer, `model.vision_model.encoder.layers[-1]`.
  2. Records activations $A \in \mathbb{R}^{196 \times 768}$ and gradients $G \in \mathbb{R}^{196 \times 768}$ of the FAKE logit (class 0).
  3. Computes token-wise relevance:
     $$R_i = \text{ReLU}\left( \sum_{d=1}^{768} A_{i,d} \cdot G_{i,d} \right)$$
  4. Reshapes the 196 tokens into a $14 \times 14$ grid ($224 / 16 = 14$) and min-max normalises it.
* **Region heatmaps** multiply the relevance map by each facial region mask from `forensic_features.py`.

#### B. CBM concepts on the dashboard
* For each upload, the engine runs the CBM on the detector's embedding. The concept panel shows each **CBM-predicted value** with its status (AUTHENTIC / SUSPICIOUS), the **automatically measured value** when a face is found, what was and wasn't measured, and the concept's Test-set R² and AUC.
* The CBM's own verdict is shown separately from the detector's.

#### C. Spatial Leakage Analysis
* **Question:** does the detector's Grad-CAM relevance fall on the face, or on the background?
  $$\text{Spatial Leakage} = \frac{\sum (R \odot M_{\text{outside face}})}{\sum R}, \qquad \text{Locality Faithfulness} = 1 - \text{Spatial Leakage}$$
* Rated low below 18%, moderate at 18–32% and elevated at 32% or more. This describes where the detector's relevance falls for one image. It does not prove what the model has learned in general.
* **CBM–detector agreement** $= 100\% - |P_{\text{detector}}(\text{FAKE}) - P_{\text{CBM}}(\text{FAKE})|$.

#### D. Human Intervention Studio (`intervene`)
* The sliders hold the CBM's five predicted bottleneck values. Moving a slider sends all five values to `POST /intervene`, which runs **only the CBM's task head**:
  $$P_{\text{CBM}}(\text{Fake}) = \sigma\big(g(s_{\text{boundary}}, s_{\text{eyes}}, s_{\text{mouth}}, s_{\text{skin}}, s_{\text{lighting}})\big)$$
  where $g$ is the trained 5→32→32→1 MLP.
* The image encoder and the detector are not re-run, and the detector's verdict never changes.
* **Reset** restores the predicted values and the stored baseline CBM output exactly. Requests still in flight when Reset is pressed are ignored.

---

### 7. `explainers.py` — SHAP, LIME and the Comparison Page
* Both explain the detector's **FAKE log-odds** on the exact 224×224 input it receives, using the single loaded model.
* **SHAP**: Partition explainer with an OpenCV-inpainting masker; attributions add up to $f(x) - f(\text{fully masked})$.
* **LIME**: quickshift superpixels, mean-colour masking, weighted ridge surrogate, fixed seed.
* `/compare` shows detector Grad-CAM with the CBM's concepts and verdict, SHAP and LIME side by side, with Spearman correlation, top-10% IoU and each method's share of evidence on the face.

---

### 8. `app.py` — Web Application & API
* `GET /`: upload page and forensic dashboard (`templates/intro.html`).
* `POST /predict`: detector prediction, Grad-CAM, region heatmaps, leakage and the CBM forward pass.
* `POST /intervene`: CBM task head on five submitted concept values; all five are required.
* `GET/POST /compare`, `POST /api/explain/<cbm|shap|lime>`, `POST /api/agreement`: the comparison page.
* If the CBM files are missing, the app still runs; only the CBM panel and the Intervention Studio are disabled.
* The detector checkpoint is loaded with `map_location='cpu'` before moving to the GPU, to avoid memory spikes.

---

## 5. Evaluation Results (Test split, 10,905 images)

From `models/cbm/eval_report.json` and `models/cbm/variants/*/eval_report.json`. Test was not used for training or model selection.

### REAL/FAKE classification

| Model | Accuracy | F1 (FAKE) | AUC | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|
| Detector | 0.9392 | 0.9409 | 0.9878 | [[4960, 453], [210, 5282]] |
| CBM (deployed) | 0.6909 | 0.6793 | 0.7672 | [[3964, 1449], [1922, 3570]] |

The detector figures come from its fp32 outputs on the same Test images, cached during the CBM embedding pass.

### Concept prediction (10,374 Test images with a face)

| Concept | R² vs. measured value | AUC of measured concept | AUC of predicted concept |
|---|---|---|---|
| Boundary | 0.308 | 0.516 | 0.596 |
| Eyes | 0.120 | 0.528 | 0.618 |
| Mouth | 0.350 | 0.616 | 0.732 |
| Skin | 0.484 | 0.542 | 0.570 |
| Lighting | 0.418 | 0.514 | 0.498 |

### Does the CBM really depend on its bottleneck?
Yes. Shuffling all five concepts across images drops the CBM's AUC from 0.767 to 0.503, which is chance.

### Concept leakage
* Predicted concepts separate REAL from FAKE better than the measured ones (for example, mouth 0.732 vs 0.616).
* The same task head reaches AUC 0.595 on the measured concepts but 0.767 on its own predicted concepts.
* **Interpretation:** the concept heads read an embedding trained to separate real from fake (a linear probe on it reaches AUC 0.988). Part of the bottleneck is therefore detector-like evidence under concept names.

### Mitigation experiment
Projecting the detector's decision direction out of the embedding before the concept heads:
* removed the excess signal from boundary and eyes,
* increased it for skin,
* left the probe AUC at 0.988,
* changed R² by at most ±0.017,
* lowered CBM AUC from 0.767 to 0.723.

It did not reduce leakage overall, so the app keeps the unmitigated CBM. Both versions are saved in `models/cbm/variants/`.

---

## 6. The Five Concepts: What They Measure and Why

| Concept | What is measured here | Forensic motivation |
| :--- | :--- | :--- |
| **Facial Boundary & Blending Seams** | Sharpness, noise and colour continuity along the detected face outline | Face-swap pipelines paste a generated face onto a host head, which can leave seams along the outline. |
| **Orbital & Ocular Inconsistencies** | Eye asymmetry, highlight positions, sharpness and texture of the eye patches | Generators can produce inconsistent eyes and reflections. Iris/pupil shape is *not* measured. |
| **Perioral & Dental Irregularities** | Lip-edge strength and mouth texture relative to the face | Mouth regions are often synthesised or blended separately. Teeth are *not* analysed. |
| **Dermal Texture & Frequency Smoothing** | High-frequency energy, spectral ratio and noise level of skin patches | Generative upsampling can smooth fine skin texture. |
| **Illumination & Chromatic Incoherence** | Shading direction and light-source colour, face vs. surroundings | A pasted face may keep the lighting of its source. Cast shadows are *not* analysed. |

The dataset does not say how its fakes were made, so motivations specific to face swaps may not apply to it. On this dataset the measured concepts are weak (Test AUC 0.51–0.62).

---

## 7. How to Present This Project

### Suggested 3-Minute Script

> **"Today I present DeepGuard, an explainable deepfake detection system.**
>
> **The problem:** a detector that only outputs a probability gives no reasons, so we can't tell whether it looks at the face or at something else.
>
> **The system:** a fine-tuned SigLIP Vision Transformer is the detector. Its test accuracy is 93.9% with AUC 0.988. Around it, we provide:
> 1. **Grad-CAM on ViT tokens**, globally and inside landmark-placed facial regions, plus a spatial leakage score that measures how much relevance falls outside the face.
> 2. **SHAP and LIME** on the same prediction, compared with agreement metrics.
> 3. **A trained Concept Bottleneck Model**: the detector's frozen encoder feeds five concept heads, and a task classifier sees only those five values. The concepts are trained on automatically measured image statistics, because the dataset has no concept annotations.
> 4. **A Human Intervention Studio**, where an analyst edits the five bottleneck values and watches the CBM's verdict respond.
>
> **Honest results:** the CBM reaches AUC 0.767, much lower than the detector, and its decision really does depend on the bottleneck. But we found concept leakage: the predicted concepts carry REAL/FAKE information that the measured statistics don't. Removing the detector's decision direction moved that leakage between concepts instead of removing it, so we report it as a limitation."

---

## 8. Common Questions & Model Answers

### Q1: Why a Vision Transformer (SigLIP) instead of a CNN?
> **Answer:** A Vision Transformer's self-attention lets every image patch interact with every other one in each layer, which suits global consistency checks across the face. A pre-trained SigLIP image classifier was available as a starting point and was fine-tuned on our dataset. We did not run a controlled comparison against CNNs, so we don't claim it is better than one on this task.

### Q2: How does Grad-CAM work on a Vision Transformer without convolution feature maps?
> **Answer:** The $224 \times 224$ image is split into $16 \times 16$ patches, giving $14 \times 14 = 196$ tokens of 768 dimensions each. We hook the final encoder layer's activations and gradients of the FAKE score, take their per-token dot product, apply ReLU, reshape to a $14 \times 14$ grid and upsample it to image size.

### Q3: What is a Concept Bottleneck Model, and is yours a real one?
> **Answer:** A CBM predicts intermediate, human-named concepts and makes its final prediction only from them. Ours is a sequential CBM: concept heads on the detector's frozen embedding, then a task head whose only input is the five concept values. Shuffling the concepts drops its AUC to chance, so the decision really goes through the bottleneck. It is an **additional** model; the detector's verdict does not depend on it.

### Q4: Where do the concept labels come from?
> **Answer:** The dataset has none, so we generate **weak labels automatically**. The YuNet face detector places regions, we measure 14 image statistics in them, and we score them as percentiles against authentic Train faces. These are measurements, not human annotations, and we label them that way in the code, the UI and the documentation.

### Q5: What is concept leakage in your CBM?
> **Answer:** It means the predicted concept values carry information the real concepts don't. Our predicted concepts separate REAL from FAKE better than the measured statistics: overall AUC 0.767 vs 0.595 for the same task head. That's because the concept heads read an embedding trained for real-vs-fake detection. We tried projecting out the detector's decision direction; it removed the excess for boundary and eyes but moved it to skin, and lowered the CBM's AUC. So we report leakage as a limitation.

### Q6: What is spatial leakage on the dashboard?
> **Answer:** It is a different measurement: the share of the detector's Grad-CAM relevance that falls outside the detected face for one image. A high value suggests the detector may be using background cues for that image. It's a per-image diagnostic, not proof about the model in general.

### Q7: How does the Human Intervention Studio work without retraining?
> **Answer:** The sliders hold the CBM's five bottleneck values. When they change, the server runs only the small trained task head on those five numbers, which takes milliseconds. Reset restores the predicted values and the original CBM output exactly. The detector is never re-run or changed, so interventions show the CBM's learned response, not a causal effect on the image.

### Q8: What optimizations did you use in `train2.py`?
> **Answer:**
> 1. **Mixed precision (`torch.amp.autocast`)** to reduce memory use and speed up training on the GPU.
> 2. **AdamW with a linear warmup scheduler** (10% warmup) to avoid early instability when fine-tuning pre-trained weights.
> 3. **Gradient norm clipping (1.0)** to stabilise training.
> 4. **Early stopping on validation loss** (patience 3), saving `best_checkpoint.pt`.

### Q9: What are the main limitations?
> **Answer:**
> - No human concept annotations; the measured concepts are weak on this dataset.
> - The CBM is far less accurate than the detector.
> - Concept leakage in the CBM was not removed by the tested mitigation.
> - Concept fidelity is moderate to low (R² 0.12–0.48).
> - SHAP and LIME evaluate the detector on masked images it never saw in training.
> - The dataset gives no information about how its fakes were generated.
