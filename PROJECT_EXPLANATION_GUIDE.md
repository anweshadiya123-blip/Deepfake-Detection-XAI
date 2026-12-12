# DeepGuard: Explainable AI (XAI) Deepfake Detection System
## Comprehensive Technical Documentation & Project Presentation Guide

---

## 1. Project Overview & Elevator Pitch

### What is the Project?
**DeepGuard** is a state-of-the-art, interpretable **Deepfake Detection System** built on top of Google's **SigLIP (Sigmoid Loss for Language Image Pre-training) Vision Transformer (ViT)**. 

### Why is it Different from Traditional Detectors?
Most existing deepfake classifiers act as **black boxes**: they output a probability score (e.g., "94% Fake"), but provide **no reasoning** to support their decision. In critical forensic, legal, or journalistic applications, black-box decisions cannot be trusted. 

DeepGuard solves this problem by integrating a **Locality-Based Concept Bottleneck Model (LCBM)** and **Concept Leakage Analysis**:
1. **Verifiable Visual Proof**: Produces patch-level Grad-CAM heatmaps showing exact image regions driving the decision.
2. **Forensic Concept Decomposition**: Breaks down the prediction into 5 canonical human-understandable forensic attributes (Boundary Seams, Eye Inconsistencies, Mouth Artifacts, Skin Smoothing, Lighting Incoherence).
3. **Shortcut & Leakage Quantification**: Measures whether the model is making decisions based on genuine facial anomalies or relying on spurious background shortcuts (**Spatial Leakage Ratio**).
4. **Interactive Counterfactual Interventions**: Allows human analysts to manipulate concept scores via real-time sliders to verify how individual forensic features affect the final classification.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Hugging Face AutoImageProcessor (224x224)]
    B --> C[SigLIP Vision Transformer Backbone]
    C --> D[Final Transformer Encoder Layer (14x14 = 196 Patches)]
    
    D --> E[Logits Classification Layer]
    E --> F[Raw Verdict: FAKE vs REAL]
    
    D --> G[ViT Gradient & Activation Hooks]
    G --> H[Grad-CAM Token Relevance Map (14x14 Grid)]
    
    H --> I[Locality Spatial Priors / Masks]
    I --> J1[Boundary & Seams]
    I --> J2[Orbital & Ocular]
    I --> J3[Perioral & Oral]
    I --> J4[Dermal & Skin Texture]
    I --> J5[Illumination & Lighting]
    
    H --> K[Background Mask]
    K --> L[Concept Leakage & Locality Faithfulness Analysis]
    
    J1 & J2 & J3 & J4 & J5 --> M[Bottleneck Calibration]
    M --> N[Interactive Counterfactual Intervention Engine]
    
    F & H & J1 & J2 & J3 & J4 & J5 & L & N --> O[Flask Web Dashboard (UI)]
```

---

## 3. Core Tech Stack & Libraries

| Technology / Library | Version / Role | Why it was used |
| :--- | :--- | :--- |
| **Python** | 3.10+ | Core language |
| **PyTorch (`torch`)** | Deep Learning Engine | Dynamic computation graphs, GPU acceleration, custom forward/backward hooks |
| **Hugging Face (`transformers`)** | ViT Model Zoo | Loaded pre-trained `SiglipForImageClassification` and image processors |
| **PyTorch AMP (`torch.amp`)** | Mixed Precision (`autocast`, `GradScaler`) | Accelerates training by 2–3x and cuts VRAM usage in half using FP16 |
| **OpenCV (`cv2`) & PIL** | Computer Vision / Image I/O | Color map thermal overlays (`COLORMAP_JET`, `COLORMAP_MAGMA`), bicubic upsampling |
| **Scikit-Learn** | Evaluation Metrics | Accuracy, F1-score (weighted), Confusion Matrices, Classification Reports |
| **Matplotlib & Seaborn** | Visualizations | Automated loss/accuracy curves and confusion matrix heatmaps |
| **Flask & Jinja2** | Full-Stack Web Framework | Lightweight web server, multipart file uploads, JSON REST API for real-time interventions |

---

## 4. Key Files & Critical Code Deep-Dive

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

### 3. `xai_engine.py` — The Explainable AI & Forensic Engine
This is the scientific core of the project. It contains four major modules:

#### A. Vision Transformer Grad-CAM (`compute_gradcam`)
* Standard Grad-CAM was designed for CNN feature maps ($C \times H \times W$). SigLIP is a Vision Transformer operating on patch tokens ($196 \times 768$).
* **How it works**:
  1. Registers forward and full-backward hooks on the final encoder layer: `model.vision_model.encoder.layers[-1]`.
  2. Extracts activation tensors $A \in \mathbb{R}^{196 \times 768}$ and backward gradient tensors $G \in \mathbb{R}^{196 \times 768}$ with respect to the target class (Class 0: Fake).
  3. Computes token-wise relevance:
     $$R_i = \text{ReLU}\left( \sum_{d=1}^{768} A_{i,d} \cdot G_{i,d} \right)$$
  4. Reshapes the 196 tokens into a spatial grid of $14 \times 14$ ($224 / 16 = 14$).
  5. Min-max normalizes relevance between $0.0$ and $1.0$.

#### B. Locality-Based Concept Bottleneck Model (LCBM)
* Defines canonical spatial locality priors across the $14 \times 14$ grid matching facial anatomy:
  - **Eyes & Orbit**: Upper-central zone (rows 3–7, cols 2–12).
  - **Mouth & Perioral**: Lower-central zone (rows 8–12, cols 4–10).
  - **Boundary & Seams**: Perimeter contour around the face.
  - **Skin & Dermal**: Cheeks, forehead, and nose bridge.
  - **Lighting & Illumination**: Global luminance consistency.
* Computes concept relevance density:
  $$\text{Density}_c = \frac{\sum (R \odot M_c)}{\sum M_c}$$
* Converts densities into interpretable anomaly scores (0–100%) and determines whether each facial region exhibits artifacts.

#### C. Concept Leakage Analysis
* **Problem**: Deepfake models often learn "shortcuts" (e.g., background blur, compression artifacts, watermark remnants) rather than facial tampering.
* **Solution**: Measures attention allocated to background regions outside the facial mask:
  $$\text{Spatial Leakage Ratio} = \frac{\sum (R \odot M_{\text{background}})}{\sum R}$$
* **Locality Faithfulness**: $1.0 - \text{Spatial Leakage Ratio}$. If background leakage is $<18\%$, the model's decision is confirmed to be tightly grounded in facial anatomy.

#### D. Counterfactual Human Intervention Engine (`intervene`)
* Allows forensic analysts to adjust concept sliders (e.g., decreasing mouth artifacts or increasing boundary seams).
* Computes the new probability directly through the calibrated linear bottleneck:
  $$P(\text{Fake}) = \sigma\left( \beta_0 + \sum_{c} w_c \cdot s_c \right)$$
* **Advantage**: Instantaneous re-calculation without re-running the full neural network forward/backward pass.

---

### 4. `app.py` — Web Application & API
* **Flask Server**:
  - `GET /`: Renders the upload UI (`templates/intro.html`).
  - `POST /predict`: Accepts image upload, runs `xai_engine.explain()`, generates base64-encoded heatmaps, and renders the comprehensive forensic report.
  - `POST /intervene`: JSON API receiving slider updates from the frontend and returning modified counterfactual predictions instantly.
* **Memory Management**: Uses `map_location='cpu'` during checkpoint loading to avoid CUDA out-of-memory spikes before shifting to GPU.

---

## 5. Summary of Forensic Concepts Detected

| Concept | What it Detects in Deepfakes | Forensic Rationale |
| :--- | :--- | :--- |
| **Facial Boundary & Blending Seams** | Edge discontinuities, warping artifacts, Poisson boundary halos | Face-swap tools (DeepFaceLab, SimSwap) paste a generated face mask onto a host head, leaving blending seams along the perimeter. |
| **Orbital & Ocular Inconsistencies** | Pupil distortion, asymmetric iris patterns, misaligned corneal specular highlights | Diffusion and GAN models struggle with consistent dual-eye specular reflections and precise round pupil morphology. |
| **Perioral & Dental Irregularities** | Blurry teeth, unnatural lip boundaries, oral cavity artifacts | Speech-driven deepfakes (wav2lip, video re-enactment) synthesize the mouth region separately, often blurring individual teeth. |
| **Dermal Texture & Smoothing** | Over-smoothed skin, loss of natural pores, high-frequency spectrum degradation | Generative upsamplers and autoencoders attenuate high-frequency skin textures, producing an overly polished or plastic appearance. |
| **Illumination Incoherence** | Light direction mismatches between face and background | Synthetic faces often preserve the lighting direction of the source actor rather than matching the target scene lighting. |

---

## 6. How to Present This Project in a Viva / Interview / Review

### Recommended 3-Minute Presentation Script:

> **"Respected evaluators, today I present DeepGuard, an Explainable AI Deepfake Detection System.**
>
> **The Problem:** Deepfakes have become photorealistic, yet existing detection systems are black boxes. They output a single confidence score with zero accountability. If a system classifies a politician or citizen as '95% Fake', we cannot tell if it detected genuine tampering or got fooled by background noise.
>
> **Our Solution:** DeepGuard pairs Google's SigLIP Vision Transformer with an Explainable AI engine. Instead of stopping at a prediction, DeepGuard explains **why** and **where** tampering occurred.
>
> **Technical Novelty:**
> 1. **Patch-Level Grad-CAM on ViT Tokens**: We extract gradient-weighted relevance maps across the 14x14 token grid from the final attention layer.
> 2. **Locality-Based Concept Bottlenecks (LCBM)**: We ground attention to 5 facial regions: Boundary Seams, Eyes, Mouth, Skin Texture, and Lighting.
> 3. **Concept Leakage Analysis**: We calculate the Spatial Leakage Ratio to prove the model is analyzing the face and not taking shortcuts from the background.
> 4. **Human-in-the-Loop Counterfactual Studio**: Forensic investigators can adjust concept sliders in our dashboard to simulate 'what-if' scenarios in real time.
>
> **Results:** We fine-tuned the model with Mixed Precision (AMP), gradient clipping, and early stopping, achieving high validation accuracy and transparent, legally defensible forensic reports."

---

## 7. Common Viva / Q&A Questions & Model Answers

### Q1: Why did you choose a Vision Transformer (SigLIP) instead of a standard CNN like ResNet or EfficientNet?
> **Answer:** CNNs have local receptive fields and rely on local convolution kernels. While good for edge detection, they struggle with global spatial consistency (like verifying if both eyes have matching specular light reflections). Vision Transformers utilize self-attention mechanisms, allowing tokens on opposite sides of the face to communicate directly. SigLIP is especially robust because it was pre-trained using sigmoid pairwise loss on large-scale datasets, providing rich visual representations for subtle generative artifacts.

### Q2: How does Grad-CAM work on a Vision Transformer since there are no 2D convolution feature maps?
> **Answer:** In a Vision Transformer, the input $224 \times 224$ image is divided into $16 \times 16$ patches, resulting in $14 \times 14 = 196$ tokens. In the final encoder block, each token has a 768-dimensional feature vector. We hook the forward activations ($196 \times 768$) and backward gradients ($196 \times 768$) with respect to the target class score. By calculating the dot product of activations and gradients and applying a ReLU activation, we get token-level importance scores. We then reshape this $196$-element vector back into a $14 \times 14$ 2D spatial grid and use bicubic interpolation to upsample it to the original image dimensions.

### Q3: What is "Concept Leakage" and why is it dangerous?
> **Answer:** In deepfake detection, models often succumb to **Clever Hans effects** or shortcut learning. For example, if fake training images were downloaded from YouTube and heavily compressed, the model might learn to detect video compression or background blur instead of facial manipulation. Concept Leakage measures the percentage of model saliency that falls into background areas outside the face. A low leakage ratio ($<18\%$) proves the model is faithful to facial anatomy rather than relying on background artifacts.

### Q4: How does the Human Intervention / Counterfactual feature work without retraining?
> **Answer:** In our Concept Bottleneck architecture, the 5 concepts act as an intermediate linear layer between the deep visual features and the final classification:
> $$P(\text{Fake}) = \text{Sigmoid}\left(\beta_0 + \sum w_c \cdot s_c\right)$$
> When a forensic investigator moves the sliders on the web interface, the system directly updates the concept activation vector $s_c$ and recomputes the sigmoid function in a fraction of a millisecond. This enables instantaneous counterfactual testing ("If the mouth was natural, would this image still be classified as fake?").

### Q5: What optimizations did you use during training in `train2.py`?
> **Answer:** 
> 1. **Mixed Precision (`torch.amp.autocast`)**: Reduces memory footprint and doubles compute throughput by running matrix multiplications in FP16.
> 2. **AdamW with Warmup Linear Scheduler**: Prevents early divergence of pre-trained transformer weights by warming up learning rate for the first 10% of steps.
> 3. **Gradient Norm Clipping (1.0)**: Stabilizes transformer backpropagation against gradient explosions.
> 4. **Early Stopping & Model Checkpointing**: Monitors validation loss with a patience threshold to prevent overfitting.
