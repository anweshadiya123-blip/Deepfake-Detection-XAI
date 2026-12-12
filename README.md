# DeepGuard: Deepfake Detection with Explainable AI

DeepGuard is a Flask web app that checks whether an image of a face is **real or fake**. It also explains the result. It uses a SigLIP Vision Transformer image classifier, fine-tuned on a labelled dataset of real and fake images. On top of the classifier, an explainability layer shows *where* the model looked, measures forensic statistics inside the detected facial regions and measures how much of the decision came from the background.

## Key Features

- **Real / fake classification** of an uploaded image, with a confidence score.
- **Grad-CAM heatmaps** taken from the last transformer layer, showing which 14×14 image patches drove the "fake" prediction.
- **Face and landmark detection** with OpenCV's YuNet model, which places the eye, mouth, skin and face-outline regions for each image.
- **Heatmaps for each region**: you can switch between the original image, global saliency and four detected facial regions (boundary, eyes, mouth, skin).
- **Concept scores** for five forensic indicators: facial boundary seams, eyes, mouth, skin texture and lighting. Each is measured from the image's pixels and scored against authentic reference faces, and each is marked **AUTHENTIC**, **SUSPICIOUS** or **UNAVAILABLE**. The panel lists what was measured, what was not, and the indicator's held-out AUC.
- **Concept leakage analysis**: locality faithfulness, the share of relevance that falls outside the detected face (spatial leakage), and a written assessment.
- **SHAP and LIME explanations** of the same model and prediction, with a **side-by-side comparison page** (`/compare`) showing CBM + Grad-CAM, SHAP and LIME together. It includes a check that all three explain the same output, and agreement metrics between the methods.
- **"What-if" sliders**: change concept scores and see the verdict of a logistic concept bottleneck, fitted on data, update straight away through the `/intervene` API.
- **Training and evaluation scripts** with early stopping, mixed-precision training, confusion matrices and loss/accuracy plots.

## Technologies Used

| Area | Tools |
|------|-------|
| Model | PyTorch, Hugging Face Transformers (`SiglipForImageClassification`) |
| Explainability | Custom Grad-CAM (PyTorch hooks), SHAP (Partition explainer), LIME (superpixels via scikit-image), OpenCV (YuNet face detector, image filters), NumPy |
| Web app | Flask, Jinja2, HTML/CSS, vanilla JavaScript, Font Awesome |
| Training and evaluation | scikit-learn (accuracy, F1, confusion matrix), Matplotlib, Seaborn |
| Image handling | Pillow |
| Testing | pytest |

The base model is [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1) on Hugging Face.

## Project Structure

```
Deepfake detection system/
├── app.py                  # Flask app: model loading and routes (/, /predict, /intervene)
├── xai_engine.py           # Grad-CAM, concept results, leakage analysis, intervention logic
├── forensic_features.py    # Face/landmark detection and per-region forensic measurements
├── concept_calibration.py  # Scores measurements vs. authentic images; fits the bottleneck
├── explainers.py           # SHAP and LIME on the shared model + method comparison
├── test_explainers.py      # Tests for SHAP, LIME, CBM consistency and the comparison page
├── dataset1.py             # PyTorch Dataset that reads images from class-named folders
├── train2.py               # Fine-tuning script (saves best_checkpoint.pt and plots)
├── test_dataset.py         # Evaluates the model on the test split
├── test_app_e2e.py         # End-to-end pytest for the Flask routes
├── download_model.py       # Downloads the base model and the YuNet face detector
├── testgpu.py              # Checks whether CUDA is available
├── requirements.txt
├── templates/
│   ├── intro.html          # Upload page and forensic dashboard
│   └── compare.html        # CBM vs SHAP vs LIME comparison page
├── static/
│   ├── css/intro.css, css/compare.css
│   ├── js/intro.js         # Heatmap switcher and intervention sliders
│   ├── js/compare.js       # Runs the three explainers and renders the comparison
│   └── images/bg.png
├── plots/                  # Training/validation/test plots
├── models/
│   ├── face_detection_yunet_2023mar.onnx   # YuNet face detector (OpenCV Zoo)
│   └── concept_calibration.npz             # Output of concept_calibration.py
├── deepfake_model/         # Downloaded model files (not committed)
├── Dataset/                # Train / Validation / Test images (not committed)
└── best_checkpoint.pt      # Fine-tuned weights (not committed)
```

## Installation and Setup

**Requirements:** Python 3.11 or newer (developed with Python 3.14). An NVIDIA GPU is optional but recommended for training.

1. **Clone the repository and create a virtual environment**

   ```bash
   git clone <your-repo-url>
   cd "Deepfake detection system"
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   > `requirements.txt` pins Linux CUDA 13 builds (`nvidia-*`, `triton`, `cuda-*`). On Windows, macOS or CPU-only machines, install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) first. Then install the other packages without the CUDA-specific lines.

3. **Download the base model**

   ```bash
   python download_model.py
   ```

   This saves the model and its image processor to `./deepfake_model`. It also saves the YuNet face detector to `./models`.

4. **(Optional) Prepare the dataset**: only needed for training or evaluation. Folder names are used as class labels:

   ```
   Dataset/
   ├── Train/       {Fake/, Real/}
   ├── Validation/  {Fake/, Real/}
   └── Test/        {Fake/, Real/}
   ```

## Running the Application

```bash
python app.py
```

Open **http://127.0.0.1:5001** in your browser. To use a different port, set the `PORT` environment variable, for example `PORT=8000 python app.py`.

If `best_checkpoint.pt` is in the project root, the app loads those fine-tuned weights. Otherwise it uses the downloaded base model. It runs on the GPU when one is available and falls back to the CPU otherwise.

### Training and evaluation

```bash
python train2.py        # fine-tune; saves best_checkpoint.pt and plots/*.png
python test_dataset.py  # evaluate on Dataset/Test; prints accuracy/F1 and saves plots/test_confusion_matrix.png
python concept_calibration.py  # rebuild models/concept_calibration.npz from Dataset/Validation and Dataset/Test
pytest test_app_e2e.py  # end-to-end route tests (needs Dataset/Validation images)
pytest test_explainers.py  # SHAP/LIME/CBM consistency and comparison page (needs Dataset/Test images)
```

`concept_calibration.py` samples 2,000 images per class from `Dataset/Validation` to build the authentic reference distributions and fit the bottleneck. It then evaluates on 1,000 images per class from `Dataset/Test`. Rerun it whenever you change `forensic_features.py` or the dataset.

Training settings in `train2.py`: AdamW (learning rate 5e-5), batch size 32, up to 10 epochs, linear schedule with 10% warmup, gradient clipping, mixed precision, and early stopping on validation loss (patience 3).

## How It Works

### Detection

1. The uploaded image is resized and normalised by the Hugging Face `AutoImageProcessor` (224×224).
2. The SigLIP Vision Transformer classifies it into two classes, `Fake` (0) and `Real` (1).
3. Softmax gives the probability of each class. The higher one is the verdict, and its probability is the confidence.

### Explainable AI

- **Grad-CAM over ViT tokens:** hooks on the final encoder layer record activations and gradients for the "fake" score. Each of the 196 tokens (a 14×14 grid) gets a relevance score: activation × gradient, summed over features, with negatives set to zero. The scores are normalised, enlarged to the image size and drawn as a colour overlay.
- **Face regions:** YuNet finds the largest face and five landmarks (eye centres, nose tip and mouth corners). From these the app places the eye patches, mouth, cheek and forehead skin, the face outline band and the surrounding area.
- **Forensic measurements**, computed from the pixels in those regions (`forensic_features.py`):

  | Concept | What is measured | Not analysed |
  |---------|------------------|--------------|
  | Boundary | Laplacian sharpness of the outline band vs. face interior; noise-level (MAD) mismatch face vs. surroundings; colour (Lab chroma) discontinuity along the outline | Geometric warping |
  | Eyes | Left/right appearance asymmetry; corneal highlight position mismatch; sharpness mismatch between eyes; ocular high-frequency texture | Iris/pupil shape |
  | Mouth | Lip-boundary edge strength and high-frequency texture vs. the face | Teeth structure |
  | Skin | High-frequency energy, FFT high-frequency ratio and noise level of cheek/forehead skin vs. the whole image | — |
  | Lighting | Shading direction (plane fit of luminance) face vs. surroundings; white-patch light-source colour face vs. surroundings | Cast-shadow geometry |

- **Concept scores** (`concept_calibration.py`): each measurement becomes a percentile against authentic reference faces. The percentiles are combined, weighted by how well each feature separated real from fake on the fit set, and then ranked against authentic faces again. A score of 90 means "more unusual than 90% of real faces". **SUSPICIOUS is at 90 or above.** If no face is found, the concepts are marked UNAVAILABLE and no score is shown.
- **Concept leakage:** the share of Grad-CAM relevance outside the detected face counts as *spatial background leakage*. *Locality faithfulness* is 100% minus that leakage. Leakage below 18% is rated low, 18–32% moderate and 32% or more elevated. *Bottleneck purity* measures how closely the concept bottleneck's probability matches the classifier's.
- **Counterfactual intervention:** the sliders send concept scores to `/intervene`. There a logistic regression, fitted on the calibration set's concept scores, produces a simulated verdict. The neural network is not run again.

> **Limitations:** the hand-crafted indicators are weak on this dataset. Held-out AUC on 1,906 Test images is about 0.51 (boundary), 0.55 (eyes), 0.63 (mouth), 0.56 (skin) and 0.50 (lighting), and the bottleneck reaches 58% accuracy. They are explanation aids that show measurable regional evidence. They are not independent detectors, and the classifier's verdict does not depend on them. The panel shows each indicator's AUC so this is visible to users.

### SHAP and LIME comparison

Open **Compare XAI** in the navbar, or click **Compare with SHAP & LIME** on a results page. All three methods use the **single model the app already loaded**: no second copy and no extra download.

- **Same input:** SHAP and LIME perturb the exact 224×224 tensor the image processor produced, converted back to an image. Its prediction is checked against the model's own output.
- **Same target:** all three explain evidence for the **FAKE** class. Grad-CAM shows positive FAKE relevance. SHAP and LIME explain FAKE log-odds, because the probability is often saturated near 100%. Each column shows the P(FAKE) it explains, with a check mark when it matches the model.
- **SHAP:** `shap.Explainer` (Partition) with an OpenCV inpainting masker. Attributions add up exactly to *f(x) − f(all masked)*.
- **LIME:** quickshift superpixels; hidden superpixels are filled with their mean colour; a weighted ridge model is fitted; the random seed is fixed.
- **Agreement:** Spearman correlation and top-10% overlap (IoU) of the FAKE-positive maps on the 14×14 token grid, plus each method's share of evidence inside the detected face.
- **Cost:** SHAP and LIME each take about 10–30 s on an RTX 3050 with 500 evaluations, and much longer on CPU. GPU memory peaks at about 0.95 GB, including the 0.35 GB model. A lock makes requests take turns on the shared model.
- **Caveats:** both methods judge the model on masked images it never saw in training. SHAP's detail depends on the evaluation budget. LIME depends on the segmentation. Different methods often disagree, and the agreement table is there to show that.

## Further Reading

See [`PROJECT_EXPLANATION_GUIDE.md`](PROJECT_EXPLANATION_GUIDE.md) for a longer technical walkthrough.
