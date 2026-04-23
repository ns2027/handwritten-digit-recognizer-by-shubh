"""One-shot training script for the MNIST DigitCNN.

Run manually:  python -m backend.ml.train   OR   cd /app/backend && python ml/train.py
Writes weights + metadata to /app/backend/ml/weights/.
"""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Ensure we can import the local model module whether run as script or module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model import DigitCNN, ARCHITECTURE_DESCRIPTION  # noqa: E402

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_PATH = WEIGHTS_DIR / "digit_cnn.pt"
META_PATH = WEIGHTS_DIR / "meta.json"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_loaders(batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False, num_workers=0)
    return train_loader, test_loader, len(train_ds), len(test_ds)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total


def main(epochs: int = 3, lr: float = 1e-3):
    device = torch.device("cpu")
    print(f"[train] device={device}")
    train_loader, test_loader, n_train, n_test = get_loaders()
    print(f"[train] train_size={n_train} test_size={n_test}")

    model = DigitCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if batch_idx % 100 == 0:
                print(f"[train] epoch={epoch} batch={batch_idx}/{len(train_loader)} "
                      f"loss={loss.item():.4f}")
        acc = evaluate(model, test_loader, device)
        print(f"[train] epoch={epoch} avg_loss={running/len(train_loader):.4f} test_acc={acc:.4f}")

    final_acc = evaluate(model, test_loader, device)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    meta = {
        "architecture": ARCHITECTURE_DESCRIPTION,
        "test_accuracy": round(final_acc, 4),
        "train_samples": n_train,
        "test_samples": n_test,
        "epochs": epochs,
        "optimizer": f"Adam(lr={lr})",
        "input_shape": "1x28x28 grayscale",
        "normalization": "mean=0.1307, std=0.3081",
        "framework": f"PyTorch {torch.__version__}",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"[train] saved weights -> {WEIGHTS_PATH}")
    print(f"[train] final test_acc={final_acc:.4f}")
    print(f"[train] meta -> {META_PATH}")


if __name__ == "__main__":
    epochs = int(os.environ.get("EPOCHS", 3))
    main(epochs=epochs)
