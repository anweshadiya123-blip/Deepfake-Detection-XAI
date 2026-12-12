from dataset1 import DeepfakeDataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_scheduler
)

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import os

def main():
    # ==========================================================
    # SETTINGS
    # ==========================================================
    MODEL_PATH = "./deepfake_model"
    TRAIN_DIR = "Dataset/Train"
    VAL_DIR = "Dataset/Validation"
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    LEARNING_RATE = 5e-5
    PATIENCE = 3
    NUM_WORKERS = 4

    os.makedirs("plots", exist_ok=True)

    # ==========================================================
    # DEVICE
    # ==========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # ==========================================================
    # LOAD PROCESSOR AND DATASETS
    # ==========================================================
    print("Loading processor...")
    processor = AutoImageProcessor.from_pretrained(MODEL_PATH)

    print("Loading datasets...")
    train_dataset = DeepfakeDataset(TRAIN_DIR, processor)
    val_dataset = DeepfakeDataset(VAL_DIR, processor)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print("Sample item keys:", train_dataset[0].keys())

    # ==========================================================
    # DATALOADERS
    # ==========================================================
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    # ==========================================================
    # LOAD MODEL
    # ==========================================================
    print("Loading model...")
    model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
    model.to(device)

    # ==========================================================
    # OPTIMIZER, SCALER, SCHEDULER
    # ==========================================================
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    scaler = GradScaler("cuda" if device.type == "cuda" else "cpu")

    num_training_steps = len(train_loader) * NUM_EPOCHS

    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(0.1 * num_training_steps),
        num_training_steps=num_training_steps
    )

    # ==========================================================
    # EARLY STOPPING
    # ==========================================================
    best_val_loss = float("inf")
    patience_counter = 0

    # ==========================================================
    # TRACKING
    # ==========================================================
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    # ==========================================================
    # TRAINING LOOP
    # ==========================================================
    for epoch in range(NUM_EPOCHS):
        print("\n" + "=" * 60)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("=" * 60)

        # ------------------------------------------------------
        # TRAINING
        # ------------------------------------------------------
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx % 100 == 0:
                print(f"Training batch {batch_idx}/{len(train_loader)}")

            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                logits = outputs.logits

            scaler.scale(loss).backward()

            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.detach().cpu().tolist())
            train_labels.extend(labels.detach().cpu().tolist())

        avg_train_loss = train_loss / len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)

        print(
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        # ------------------------------------------------------
        # VALIDATION
        # ------------------------------------------------------
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx % 100 == 0:
                    print(f"Validation batch {batch_idx}/{len(val_loader)}")

                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with autocast(device_type=device.type):
                    outputs = model(pixel_values=pixel_values, labels=labels)
                    loss = outputs.loss
                    logits = outputs.logits

                val_loss += loss.item()

                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels.cpu().tolist())

        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average="weighted")

        print(
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        # ------------------------------------------------------
        # SAVE METRICS
        # ------------------------------------------------------
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # ------------------------------------------------------
        # CONFUSION MATRIX
        # ------------------------------------------------------
        cm = confusion_matrix(val_labels, val_preds)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - Epoch {epoch + 1}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"plots/confusion_matrix_epoch_{epoch + 1}.png")
        plt.close()

        print(f"Saved confusion matrix for epoch {epoch + 1}")

        # ------------------------------------------------------
        # EARLY STOPPING & CHECKPOINT
        # ------------------------------------------------------
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                "best_checkpoint.pt"
            )

            print("Model improved. Checkpoint saved.")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

        # Clear unused GPU memory
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ==========================================================
    # FINAL PLOTS
    # ==========================================================

    # Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/loss_curve.png")
    plt.close()

    # Accuracy Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/accuracy_curve.png")

    plt.close()

    print("\nTraining completed.")
    print("Saved:")
    print("- best_checkpoint.pt")
    print("- plots/confusion_matrix_epoch_*.png")
    print("- plots/loss_curve.png")
    print("- plots/accuracy_curve.png")

if __name__ == '__main__':
    main()