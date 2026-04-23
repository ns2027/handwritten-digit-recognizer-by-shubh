"""Inference utilities: load weights, preprocess images, predict."""
import base64
import io
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .model import DigitCNN, ARCHITECTURE_DESCRIPTION

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "digit_cnn.pt"
META_PATH = WEIGHTS_DIR / "meta.json"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

_model: DigitCNN | None = None
_meta: dict = {}


def is_ready() -> bool:
    return _model is not None


def load_model() -> bool:
    """Load model weights if they exist. Returns True on success."""
    global _model, _meta
    if not WEIGHTS_PATH.exists():
        return False
    model = DigitCNN()
    state = torch.load(str(WEIGHTS_PATH), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    _model = model
    if META_PATH.exists():
        _meta = json.loads(META_PATH.read_text())
    else:
        _meta = {"architecture": ARCHITECTURE_DESCRIPTION}
    return True


def get_meta() -> dict:
    base = {
        "architecture": ARCHITECTURE_DESCRIPTION,
        "input_shape": "1x28x28 grayscale",
        "framework": f"PyTorch {torch.__version__}",
        "ready": is_ready(),
    }
    base.update(_meta)
    base["ready"] = is_ready()
    return base


def _decode_b64_image(data: str) -> Image.Image:
    """Accept data URL or raw base64 and return PIL Image (RGBA or L)."""
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw))


def _preprocess(img: Image.Image, invert_if_light_bg: bool = True) -> torch.Tensor:
    """Turn any user-provided image into a normalized 1x1x28x28 tensor.

    MNIST convention: digit is WHITE on BLACK background. If the user draws
    black on white (our canvas) or uploads a white-bg image, invert colors
    so the stroke is bright.
    """
    # Flatten alpha on white background first, then convert to grayscale
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg.convert("L")
    else:
        img = img.convert("L")

    arr = np.asarray(img, dtype=np.float32)

    if invert_if_light_bg and arr.mean() > 127:
        arr = 255.0 - arr

    # Crop to bounding box of non-background pixels to center the digit
    mask = arr > 30
    if mask.any():
        ys, xs = np.where(mask)
        top, bottom = ys.min(), ys.max()
        left, right = xs.min(), xs.max()
        arr = arr[top:bottom + 1, left:right + 1]

    # Resize longest side to 20px, then pad to 28x28 (classic MNIST preprocessing)
    h, w = arr.shape
    if h == 0 or w == 0:
        arr = np.zeros((28, 28), dtype=np.float32)
    else:
        cropped = Image.fromarray(arr.astype(np.uint8), mode="L")
        if h > w:
            new_h = 20
            new_w = max(1, int(round(w * 20.0 / h)))
        else:
            new_w = 20
            new_h = max(1, int(round(h * 20.0 / w)))
        cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        padded = Image.new("L", (28, 28), color=0)
        padded.paste(cropped, ((28 - new_w) // 2, (28 - new_h) // 2))
        arr = np.asarray(padded, dtype=np.float32)

    arr = arr / 255.0
    arr = (arr - MNIST_MEAN) / MNIST_STD
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
    return tensor


def predict_from_image(img: Image.Image) -> Tuple[int, float, List[float], str]:
    """Return (predicted_digit, confidence, probabilities_0_to_9, thumbnail_data_url)."""
    if _model is None:
        raise RuntimeError("Model is not loaded")

    tensor = _preprocess(img)
    with torch.no_grad():
        logits = _model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).tolist()

    digit = int(np.argmax(probs))
    confidence = float(probs[digit])

    # Build thumbnail (48x48 of the centered digit) for history display.
    thumb_arr = tensor.squeeze().numpy()
    thumb_arr = (thumb_arr * MNIST_STD + MNIST_MEAN) * 255.0
    thumb_arr = np.clip(thumb_arr, 0, 255).astype(np.uint8)
    thumb_img = Image.fromarray(thumb_arr, mode="L").resize((56, 56), Image.Resampling.NEAREST)
    # Invert back to dark-on-light for display
    thumb_img = ImageOps.invert(thumb_img)
    buf = io.BytesIO()
    thumb_img.save(buf, format="PNG")
    thumbnail_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return digit, confidence, [float(p) for p in probs], thumbnail_data_url


def predict_from_base64(data: str) -> Tuple[int, float, List[float], str]:
    img = _decode_b64_image(data)
    return predict_from_image(img)


def predict_from_bytes(raw: bytes) -> Tuple[int, float, List[float], str]:
    img = Image.open(io.BytesIO(raw))
    return predict_from_image(img)
