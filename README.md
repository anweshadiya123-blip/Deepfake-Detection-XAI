# DeepGuard: Deepfake Detection with Explainable AI

DeepGuard is a Flask web app that checks whether an image of a face is **real or fake**. It also explains the result. It uses a SigLIP Vision Transformer image classifier, fine-tuned on a labelled dataset of real and fake images. On top of the classifier, an explainability layer shows *where* the model looked, links that evidence to facial regions and measures how much of the decision came from the background.

## Key Features

- **Real / fake classification** of an uploaded image, with a confidence score.
- **Grad-CAM heatmaps** taken from the last transformer layer, showing which 14×14 image patches drove the "fake" prediction.
- **Heatmaps for each region**: you can switch between the original image, global saliency and four facial regions (boundary, eyes, mouth, skin).
- **Concept scores** for five forensic indicators: facial boundary seams, eyes, mouth, skin texture and lighting. Each is marked as anomalous or nominal.
- **Concept leakage analysis**: locality faithfulness, the share of relevance that falls in the background (spatial leakage), and a written assessment.
- **"What-if" sliders**: change concept scores and see a simulated verdict update straight away through the `/intervene` API.
- **Training and evaluation scripts** with early stopping, mixed-precision training, confusion matrices and loss/accuracy plots.

## Technologies Used

| Area | Tools |
|------|-------|
| Model | PyTorch, Hugging Face Transformers (`SiglipForImageClassification`) |
| Explainability | Custom Grad-CAM (PyTorch hooks), NumPy, OpenCV |
| Web app | Flask, Jinja2, HTML/CSS, vanilla JavaScript, Font Awesome |
| Training and evaluation | scikit-learn (accuracy, F1, confusion matrix), Matplotlib, Seaborn |
| Image handling | Pillow |
| Testing | pytest |

The base model is [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1) on Hugging Face.

## Project Structure

```
Deepfake detection system/
├── app.py                  # Flask app: model loading and routes (/, /predict, /intervene)
├── xai_engine.py           # Grad-CAM, concept scoring, leakage analysis, intervention logic
├── dataset1.py             # PyTorch Dataset that reads images from class-named folders
├── train2.py               # Fine-tuning script (saves best_checkpoint.pt and plots)
├── test_dataset.py         # Evaluates the model on the test split
├── test_app_e2e.py         # End-to-end pytest for the Flask routes
├── download_model.py       # Downloads the base model into ./deepfake_model
├── testgpu.py              # Checks whether CUDA is available
├── requirements.txt
├── templates/
│   └── intro.html          # Upload page and forensic dashboard
├── static/
│   ├── css/intro.css
│   ├── js/intro.js         # Heatmap switcher and intervention sliders
│   └── images/bg.png
├── plots/                  # Training/validation/test plots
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
   pip install opencv-python pytest
   ```

   > `opencv-python` (used by `xai_engine.py`) and `pytest` are not listed in `requirements.txt` yet, so install them separately.
   > `requirements.txt` pins Linux CUDA 13 builds (`nvidia-*`, `triton`, `cuda-*`). On Windows, macOS or CPU-only machines, install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) first. Then install the other packages without the CUDA-specific lines.

3. **Download the base model**

   ```bash
   python download_model.py
   ```

   This saves the model and its image processor to `./deepfake_model`.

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
pytest test_app_e2e.py  # end-to-end route tests (needs Dataset/Validation images)
```

Training settings in `train2.py`: AdamW (learning rate 5e-5), batch size 32, up to 10 epochs, linear schedule with 10% warmup, gradient clipping, mixed precision, and early stopping on validation loss (patience 3).

## How It Works

### Detection

1. The uploaded image is resized and normalised by the Hugging Face `AutoImageProcessor` (224×224).
2. The SigLIP Vision Transformer classifies it into two classes, `Fake` (0) and `Real` (1).
3. Softmax gives the probability of each class. The higher one is the verdict, and its probability is the confidence.

### Explainable AI

- **Grad-CAM over ViT tokens:** hooks on the final encoder layer record activations and gradients for the "fake" score. Each of the 196 tokens (a 14×14 grid) gets a relevance score: activation × gradient, summed over features, with negatives set to zero. The scores are normalised, enlarged to the image size and drawn as a colour overlay.
- **Region-based concept scores:** fixed spatial masks on the 14×14 grid stand for facial regions: eyes, mouth, face boundary, skin and lighting. Each concept score comes from how much Grad-CAM relevance falls inside its region, scaled by the predicted fake probability. Scores of 50% or more are marked as anomalous.
- **Concept leakage:** relevance that falls outside the facial-region masks counts as *spatial background leakage*. *Locality faithfulness* is 100% minus that leakage. Leakage below 18% is rated low, 18–32% moderate and 32% or more elevated. *Bottleneck purity* measures how closely the concept-based estimate matches the classifier's own probability.
- **Counterfactual intervention:** the sliders send concept scores to `/intervene`. There, a weighted linear combination with fixed concept weights and a sigmoid produces a simulated verdict. The neural network is not run again.

> **Limitations:** the region masks are fixed positions on the grid. They assume a roughly centred, front-facing face, and the app does not detect faces. Concept weights are set by hand rather than learned. Treat the concept scores and the simulated verdict as explanation aids, not as separate detectors.

## Further Reading

See [`PROJECT_EXPLANATION_GUIDE.md`](PROJECT_EXPLANATION_GUIDE.md) for a longer technical walkthrough.
