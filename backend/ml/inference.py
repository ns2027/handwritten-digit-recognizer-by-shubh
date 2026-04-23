"""Inference utilities: load weights, preprocess images, predict."""
import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy import ndimage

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


# ============================================================
# Multi-digit recognition (segmentation via connected components)
# ============================================================
def _normalize_to_mnist_like_array(img: Image.Image) -> np.ndarray:
    """Return a 2D float array where the digit is bright (high values) on black bg."""
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg.convert("L")
    else:
        img = img.convert("L")

    arr = np.asarray(img, dtype=np.float32)
    if arr.mean() > 127:
        arr = 255.0 - arr
    return arr


def _region_to_tensor(region: np.ndarray) -> torch.Tensor:
    """Turn a cropped digit region (2D array, bright-on-dark) into a 1x1x28x28 tensor."""
    h, w = region.shape
    if h == 0 or w == 0:
        arr = np.zeros((28, 28), dtype=np.float32)
    else:
        pil = Image.fromarray(region.astype(np.uint8), mode="L")
        if h > w:
            new_h = 20
            new_w = max(1, int(round(w * 20.0 / h)))
        else:
            new_w = 20
            new_h = max(1, int(round(h * 20.0 / w)))
        pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        padded = Image.new("L", (28, 28), color=0)
        padded.paste(pil, ((28 - new_w) // 2, (28 - new_h) // 2))
        arr = np.asarray(padded, dtype=np.float32)

    arr = arr / 255.0
    arr = (arr - MNIST_MEAN) / MNIST_STD
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()


def _thumb_from_region(region: np.ndarray) -> str:
    """Produce a 56x56 dark-on-light PNG data URL for UI display."""
    tensor = _region_to_tensor(region)
    arr = tensor.squeeze().numpy()
    arr = (arr * MNIST_STD + MNIST_MEAN) * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((56, 56), Image.Resampling.NEAREST)
    img = ImageOps.invert(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def predict_multi_from_image(
    img: Image.Image,
    threshold: int = 30,
    min_area_ratio: float = 0.0015,
) -> Dict:
    """Segment the canvas into digits left-to-right and classify each.

    Returns:
        {
          "composite_number": "347",
          "digits": [
            {"digit": 3, "confidence": 0.98, "probabilities": [...], "bbox": [x,y,w,h], "thumbnail": "data:image/png..."},
            ...
          ],
          "overall_confidence": 0.95,
          "thumbnail": "data:image/png..."   // composite thumbnail of the whole input
        }
    """
    if _model is None:
        raise RuntimeError("Model is not loaded")

    arr = _normalize_to_mnist_like_array(img)
    H, W = arr.shape
    min_area = max(40, int(H * W * min_area_ratio))

    binary = arr > threshold
    labeled, n = ndimage.label(binary)
    if n == 0:
        return {
            "composite_number": "",
            "digits": [],
            "overall_confidence": 0.0,
            "thumbnail": _thumb_from_region(arr),
        }

    components = []
    for label_idx in range(1, n + 1):
        ys, xs = np.where(labeled == label_idx)
        if ys.size < min_area:
            continue
        top, bottom = int(ys.min()), int(ys.max())
        left, right = int(xs.min()), int(xs.max())
        components.append((left, top, right, bottom))

    if not components:
        return {
            "composite_number": "",
            "digits": [],
            "overall_confidence": 0.0,
            "thumbnail": _thumb_from_region(arr),
        }

    # Merge horizontally overlapping components (e.g., disconnected parts of "4" or "5")
    components.sort(key=lambda b: b[0])
    merged = [components[0]]
    for left, top, right, bottom in components[1:]:
        ml, mt, mr, mb = merged[-1]
        overlap = min(right, mr) - max(left, ml)
        width_ref = min(right - left, mr - ml) + 1
        if overlap > 0.4 * width_ref:  # significant horizontal overlap → same digit
            merged[-1] = (min(ml, left), min(mt, top), max(mr, right), max(mb, bottom))
        else:
            merged.append((left, top, right, bottom))

    digits_out = []
    confidences = []
    for (left, top, right, bottom) in merged:
        # add a small margin proportional to digit height
        dh = bottom - top + 1
        dw = right - left + 1
        pad = max(2, int(0.12 * max(dh, dw)))
        top_coord = max(0, top - pad)
        bottom_coord = min(H, bottom + pad + 1)
        left_coord = max(0, left - pad)
        right_coord = min(W, right + pad + 1)
        region = arr[top_coord:bottom_coord, left_coord:right_coord]
        tensor = _region_to_tensor(region)
        with torch.no_grad():
            logits = _model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).tolist()
        digit = int(np.argmax(probs))
        conf = float(probs[digit])
        confidences.append(conf)
        digits_out.append({
            "digit": digit,
            "confidence": conf,
            "probabilities": [float(p) for p in probs],
            "bbox": [int(left_coord), int(top_coord), int(right_coord - left_coord), int(bottom_coord - top_coord)],
            "thumbnail": _thumb_from_region(region),
        })

    composite = "".join(str(d["digit"]) for d in digits_out)
    overall = float(np.mean(confidences)) if confidences else 0.0
    return {
        "composite_number": composite,
        "digits": digits_out,
        "overall_confidence": overall,
        "thumbnail": _thumb_from_region(arr),
    }


def predict_multi_from_base64(data: str) -> Dict:
    return predict_multi_from_image(_decode_b64_image(data))


def predict_multi_from_bytes(raw: bytes) -> Dict:
    return predict_multi_from_image(Image.open(io.BytesIO(raw)))
