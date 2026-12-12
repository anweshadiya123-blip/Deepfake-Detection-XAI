import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification
from torch.amp import autocast
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Import your custom dataset class
from dataset1 import DeepfakeDataset

def test_on_dataset():
    print("Initializing Testing on Test Dataset...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Paths and Settings
    MODEL_PATH = "./deepfake_model"
    TEST_DIR = "Dataset/Test"
    CHECKPOINT_PATH = "best_checkpoint.pt"
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    if not os.path.exists(TEST_DIR):
        print(f"\nError: The folder '{TEST_DIR}' does not exist.")
        print("Please make sure your test dataset is located there.")
        return
        
    # 1. Load Processor & Dataset
    print("\nLoading processor and dataset...")
    processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
    test_dataset = DeepfakeDataset(TEST_DIR, processor)
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS, 
        pin_memory=(device.type == "cuda")
    )
    print(f"Total test images: {len(test_dataset)}")
    
    # 2. Load Model & Trained Weights
    print("\nLoading model architecture and your trained weights...")
    model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
    
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Successfully loaded weights from '{CHECKPOINT_PATH}'.")
    else:
        print(f"Warning: '{CHECKPOINT_PATH}' not found! Running with un-trained base model.")
        
    model.to(device)
    model.eval()
    
    # 3. Testing Loop
    print("\nStarting evaluation... This may take a few minutes depending on the dataset size.")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx % 50 == 0:
                print(f"Processing batch {batch_idx}/{len(test_loader)}...")
                
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            # Forward pass (using mixed precision if on GPU for speed)
            if device.type == "cuda":
                with autocast(device_type="cuda"):
                    outputs = model(pixel_values=pixel_values)
            else:
                outputs = model(pixel_values=pixel_values)
                
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            
    # 4. Calculate Final Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    
    print("\n" + "="*50)
    print("🏆 FINAL TESTING RESULTS 🏆")
    print("="*50)
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")
    print("="*50)
    
    # Get class names (e.g. ['Fake', 'Real'])
    class_names = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    
    print("\nDetailed Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # 5. Plot Confusion Matrix
    os.makedirs("plots", exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Test Dataset Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("plots/test_confusion_matrix.png")
    plt.close()
    
    print(f"\n✅ Saved detailed confusion matrix to: plots/test_confusion_matrix.png")

if __name__ == "__main__":
    test_on_dataset()
