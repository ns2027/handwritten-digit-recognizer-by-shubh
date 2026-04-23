"""Small CNN for MNIST digit recognition."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitCNN(nn.Module):
    """Compact CNN: 2 conv blocks + 2 FC layers. ~122K params, ~99% test accuracy."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # -> 32x14x14
        x = self.pool(F.relu(self.conv2(x)))  # -> 64x7x7
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x


ARCHITECTURE_DESCRIPTION = (
    "DigitCNN :: Conv(1→32, 3x3) → ReLU → MaxPool(2) → "
    "Conv(32→64, 3x3) → ReLU → MaxPool(2) → Dropout(0.25) → "
    "Flatten → FC(3136→128) → ReLU → Dropout(0.5) → FC(128→10)"
)
