import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from backend.app.config import settings
from backend.app.model.classifier import ChestXrayClassifier
from backend.app.utils.logger import logger

class ChestXrayDataset(Dataset):
    """
    Custom PyTorch Dataset for NIH ChestX-ray14 / RSNA Pneumonia dataset.
    """
    def __init__(self, image_paths: list, labels: list, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms():
    """Returns training and validation transforms with data augmentation."""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str = "densenet121",
    num_epochs: int = 10,
    lr: float = 1e-4,
    save_path: str = None
):
    """
    Trains the Chest X-Ray disease classifier using transfer learning.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting training pipeline on device: {device}")

    model = ChestXrayClassifier(model_name=model_name, num_classes=len(settings.DISEASES), pretrained=True)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_loss = float("inf")
    save_path = save_path or os.path.join(settings.MODEL_WEIGHTS_DIR, f"chest_xray_{model_name}.pth")

    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        scheduler.step()

        # Validation step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

        val_loss = val_loss / len(val_loader.dataset)
        elapsed = time.time() - start_time

        logger.info(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {elapsed:.2f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            logger.info(f"Checkpoint saved to {save_path} (Val Loss: {val_loss:.4f})")

    logger.info("Training pipeline completed successfully.")
    return model, save_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Chest X-Ray Classification Model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--model", type=str, default="densenet121", help="Architecture: densenet121, resnet50")
    args = parser.parse_args()
    
    logger.info(f"Training script ready. Options: {args}")
