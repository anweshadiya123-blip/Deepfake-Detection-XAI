# dataset.py

import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, processor):
        """
        root_dir: path to Train/Validation/Test folder
        processor: Hugging Face image processor
        """
        self.root_dir = root_dir
        self.processor = processor

        self.image_paths = []
        self.labels = []

        # Folder names = class labels
        self.classes = sorted(os.listdir(root_dir))

        for label, class_name in enumerate(self.classes):
            class_path = os.path.join(root_dir, class_name)

            for img_name in os.listdir(class_path):
                img_path = os.path.join(class_path, img_name)

                self.image_paths.append(img_path)
                self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(image_path).convert("RGB")

        # Use Hugging Face processor (IMPORTANT)
        inputs = self.processor(images=image, return_tensors="pt")

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(label)
        }
if __name__ == "__main__":
    print("Dataset module loaded successfully")