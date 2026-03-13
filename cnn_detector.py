"

import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from typing import Tuple, List

# ── Constants ──────────────────────────────────────────────────────────────────
INTERFERENCE_CLASSES = [
    "none", "co-channel", "adjacent-channel",
    "intermod", "rogue-transmitter", "external"
]
NUM_CLASSES  = len(INTERFERENCE_CLASSES)
IMG_H, IMG_W = 128, 128
BATCH_SIZE   = 32
EPOCHS       = 30
LR           = 1e-3
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Synthetic Spectrogram Generator (used when no real data is available) ──────

def make_synthetic_spectrogram(
        interference_type: str,
        h: int = IMG_H,
        w: int = IMG_W
) -> np.ndarray:
    """
    Produce a synthetic single-channel spectrogram for a given interference class.
    In production this would come from FFT/STFT of IQ samples.
    """
    spec = np.random.randn(h, w).astype(np.float32) * 0.1  # noise floor

    if interference_type == "co-channel":
        # Strong horizontal band at mid-frequency
        band = np.random.randint(h // 3, 2 * h // 3)
        spec[band - 4:band + 4, :] += np.random.uniform(0.6, 1.0, (8, w))

    elif interference_type == "adjacent-channel":
        # Leakage on left / right edge
        spec[:, :8]  += np.random.uniform(0.3, 0.7, (h, 8))
        spec[:, -8:] += np.random.uniform(0.3, 0.7, (h, 8))

    elif interference_type == "intermod":
        # Multiple harmonic spikes
        for _ in range(random.randint(3, 6)):
            r = np.random.randint(0, h)
            spec[r, :] += np.random.uniform(0.4, 0.8, w)

    elif interference_type == "rogue-transmitter":
        # Narrow strong spike at a random frequency
        col = np.random.randint(0, w)
        spec[:, col - 2:col + 2] += np.random.uniform(0.8, 1.2, (h, 4))

    elif interference_type == "external":
        # Broadband wideband elevation
        spec += np.random.uniform(0.2, 0.5, (h, w))

    # None: just noise
    spec = np.clip(spec, 0, 1)
    return spec


# ── Dataset ────────────────────────────────────────────────────────────────────

import random

class SpectrogramDataset(Dataset):
    """
    Accepts either:
      • a list of (spectrogram_array, label_str) tuples  [synthetic / real]
      • a CSV path (tabular fallback – features converted to pseudo-spectrogram)
    """

    def __init__(
        self,
        data: List[Tuple[np.ndarray, str]],
        augment: bool = False,
    ):
        self.data    = data
        self.augment = augment
        self.le      = LabelEncoder()
        self.le.fit(INTERFERENCE_CLASSES)

        self.transform = transforms.Compose([
            transforms.ToTensor(),          # (H,W) → (1,H,W), scaled [0,1]
            transforms.Resize((IMG_H, IMG_W)),
        ])
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)),
        ]) if augment else None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        spec_arr, label_str = self.data[idx]
        # spec_arr: (H, W) float32 in [0,1]
        tensor = torch.tensor(spec_arr, dtype=torch.float32).unsqueeze(0)  # (1,H,W)
        if self.augment and self.aug:
            tensor = self.aug(tensor)
        label = self.le.transform([label_str])[0]
        return tensor, torch.tensor(label, dtype=torch.long)


def build_synthetic_dataset(samples_per_class: int = 500):
    data = []
    for cls in INTERFERENCE_CLASSES:
        for _ in range(samples_per_class):
            spec = make_synthetic_spectrogram(cls)
            data.append((spec, cls))
    random.shuffle(data)
    return data


# ── Model ──────────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class InterferenceCNN(nn.Module):
    """
    Lightweight ResNet-style CNN for spectrogram classification.
    Input  : (B, 1, 128, 128)
    Output : (B, NUM_CLASSES) logits
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResidualBlock(32), ResidualBlock(32))

        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(ResidualBlock(64), ResidualBlock(64))

        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.layer3 = nn.Sequential(ResidualBlock(128))

        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.down1(x)
        x = self.layer2(x)
        x = self.down2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=-1)


# ── Training pipeline ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss   = criterion(logits, labels)
        total_loss += loss.item() * len(labels)
        preds   = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total   += len(labels)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


def train(save_path: str = "interference_cnn.pt"):
    print(f"Device: {DEVICE}")

    # ── Build dataset ──
    all_data  = build_synthetic_dataset(samples_per_class=400)
    split     = int(0.8 * len(all_data))
    train_ds  = SpectrogramDataset(all_data[:split],  augment=True)
    val_ds    = SpectrogramDataset(all_data[split:],  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Model / optimizer ──
    model     = InterferenceCNN().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        vl_loss, vl_acc, preds, labels = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"Epoch {epoch:03d}/{EPOCHS}  "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f}  "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc:.3f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": vl_acc,
                "classes": INTERFERENCE_CLASSES,
            }, save_path)

    # Final report
    le = LabelEncoder().fit(INTERFERENCE_CLASSES)
    print("\n" + classification_report(labels, preds, target_names=INTERFERENCE_CLASSES))
    print(f"Best val accuracy: {best_val_acc:.4f}  →  saved to {save_path}")
    return model


# ── Inference ──────────────────────────────────────────────────────────────────

class InterferenceDetector:
    """
    Production inference wrapper.
    Usage:
        detector = InterferenceDetector("interference_cnn.pt")
        result   = detector.predict(spectrogram_array)
        # → {"interference_type": "co-channel", "confidence": 0.94, "all_scores": {...}}
    """

    def __init__(self, checkpoint_path: str, device: torch.device = DEVICE):
        self.device = device
        ckpt        = torch.load(checkpoint_path, map_location=device)
        self.model  = InterferenceCNN(num_classes=NUM_CLASSES).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.classes = ckpt.get("classes", INTERFERENCE_CLASSES)

    @torch.no_grad()
    def predict(self, spectrogram: np.ndarray) -> dict:
        """
        spectrogram : np.ndarray of shape (H, W), values in [0, 1]
        Returns dict with 'interference_type', 'confidence', 'all_scores'
        """
        tensor = torch.tensor(spectrogram, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tensor = F.interpolate(tensor, size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)
        tensor = tensor.to(self.device)

        probs = self.model.predict_proba(tensor).squeeze(0).cpu().numpy()
        idx   = int(probs.argmax())
        return {
            "interference_type": self.classes[idx],
            "confidence":        float(probs[idx]),
            "all_scores":        {cls: float(p) for cls, p in zip(self.classes, probs)},
        }

    def predict_batch(self, spectrograms: List[np.ndarray]) -> List[dict]:
        return [self.predict(s) for s in spectrograms]


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Train a fresh model on synthetic data
    trained_model = train(save_path="interference_cnn.pt")

    # Demonstrate inference
    if os.path.exists("interference_cnn.pt"):
        detector = InterferenceDetector("interference_cnn.pt")
        test_spec = make_synthetic_spectrogram("rogue-transmitter")
        result    = detector.predict(test_spec)
        print("\nInference example:")
        print(f"  Predicted : {result['interference_type']}  ({result['confidence']*100:.1f}%)")
        for cls, score in result["all_scores"].items():
            bar = "█" * int(score * 30)
            print(f"  {cls:<22} {bar}  {score:.3f}")
