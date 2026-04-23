"""Backend API tests for MNIST Vision."""
import base64
import io
import os

import pytest
import requests
from PIL import Image, ImageDraw, ImageFont

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "https://digit-recognizer-7.preview.emergentagent.com").rstrip("/")
API = f"{BASE_URL}/api"


def _make_digit_png(digit: str = "7", size: int = 200) -> bytes:
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 160)
    except Exception:
        font = ImageFont.load_default()
    draw.text((size * 0.25, size * 0.05), digit, fill=0, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_multidigit_png(text: str, height: int = 200) -> bytes:
    """Render multi-digit text with wide spacing for segmentation tests."""
    font = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", 150)
    # Measure with generous spacing between digits
    gap = 40
    widths = []
    for ch in text:
        bbox = font.getbbox(ch)
        widths.append(bbox[2] - bbox[0])
    total_w = sum(widths) + gap * (len(text) - 1) + 80
    img = Image.new("L", (total_w, height), 255)
    draw = ImageDraw.Draw(img)
    x = 40
    for ch, w in zip(text, widths):
        draw.text((x, 10), ch, fill=0, font=font)
        x += w + gap
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    return s


class TestRoot:
    def test_root(self, client):
        r = client.get(f"{API}/")
        assert r.status_code == 200
        data = r.json()
        assert data["service"] == "mnist-vision"
        assert data["model_ready"] is True

    def test_model_info(self, client):
        r = client.get(f"{API}/model-info")
        assert r.status_code == 200
        data = r.json()
        assert data["ready"] is True
        assert data["architecture"]
        assert data["framework"]
        assert data["test_accuracy"] and data["test_accuracy"] > 0.95
        assert data["train_samples"] == 60000


class TestPredict:
    def test_predict_base64(self, client):
        png = _make_digit_png("7")
        b64 = "data:image/png;base64," + base64.b64encode(png).decode()
        r = client.post(f"{API}/predict", json={"image_base64": b64, "source": "canvas"})
        assert r.status_code == 200, r.text
        data = r.json()
        assert 0 <= data["predicted_digit"] <= 9
        assert 0 <= data["confidence"] <= 1
        assert len(data["probabilities"]) == 10
        assert abs(sum(data["probabilities"]) - 1.0) < 0.01
        assert data["thumbnail"].startswith("data:image")
        assert "id" in data and "created_at" in data

    def test_predict_invalid_base64(self, client):
        r = client.post(f"{API}/predict", json={"image_base64": "not-valid-base64!!!", "source": "canvas"})
        assert r.status_code == 400

    def test_predict_upload(self, client):
        png = _make_digit_png("3")
        files = {"file": ("three.png", png, "image/png")}
        r = client.post(f"{API}/predict/upload", files=files)
        assert r.status_code == 200, r.text
        data = r.json()
        assert 0 <= data["predicted_digit"] <= 9
        assert len(data["probabilities"]) == 10
        assert data["source"] == "upload"


class TestHistory:
    def test_history_flow(self, client):
        # ensure we have at least one record
        png = _make_digit_png("1")
        b64 = "data:image/png;base64," + base64.b64encode(png).decode()
        client.post(f"{API}/predict", json={"image_base64": b64, "source": "canvas"})

        r = client.get(f"{API}/history")
        assert r.status_code == 200
        items = r.json()
        assert isinstance(items, list)
        assert len(items) >= 1
        # most recent first
        if len(items) > 1:
            assert items[0]["created_at"] >= items[1]["created_at"]

    def test_clear_history(self, client):
        r = client.delete(f"{API}/history")
        assert r.status_code == 200
        assert "deleted" in r.json()
        r2 = client.get(f"{API}/history")
        assert r2.status_code == 200
        assert r2.json() == []


class TestMultiDigit:
    """Multi-digit recognition endpoints."""

    @pytest.mark.parametrize("text", ["34", "347", "1729"])
    def test_predict_multi_base64(self, client, text):
        png = _make_multidigit_png(text)
        b64 = "data:image/png;base64," + base64.b64encode(png).decode()
        r = client.post(f"{API}/predict/multi", json={"image_base64": b64, "source": "canvas"})
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["composite_number"] == text, f"expected {text}, got {data['composite_number']}"
        assert len(data["digits"]) == len(text)
        assert 0 <= data["overall_confidence"] <= 1
        assert data["thumbnail"].startswith("data:image")
        assert data["source"] == "canvas"
        # each segment validation
        for seg in data["digits"]:
            assert 0 <= seg["digit"] <= 9
            assert len(seg["probabilities"]) == 10
            assert len(seg["bbox"]) == 4
            assert seg["thumbnail"].startswith("data:image")

    def test_predict_multi_upload(self, client):
        png = _make_multidigit_png("347")
        files = {"file": ("composite.png", png, "image/png")}
        r = client.post(f"{API}/predict/multi/upload", files=files)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["source"] == "upload"
        assert data["composite_number"] == "347"
        assert len(data["digits"]) == 3

    def test_multi_history_list(self, client):
        # clear then create one
        client.delete(f"{API}/history/multi")
        png = _make_multidigit_png("34")
        b64 = "data:image/png;base64," + base64.b64encode(png).decode()
        r = client.post(f"{API}/predict/multi", json={"image_base64": b64, "source": "canvas"})
        assert r.status_code == 200

        png2 = _make_multidigit_png("347")
        b64_2 = "data:image/png;base64," + base64.b64encode(png2).decode()
        r2 = client.post(f"{API}/predict/multi", json={"image_base64": b64_2, "source": "canvas"})
        assert r2.status_code == 200

        h = client.get(f"{API}/history/multi")
        assert h.status_code == 200
        items = h.json()
        assert isinstance(items, list)
        assert len(items) >= 2
        # most recent first
        assert items[0]["created_at"] >= items[1]["created_at"]
        assert items[0]["composite_number"] == "347"

    def test_clear_multi_history_isolated(self, client):
        # Seed single + multi, then clear only multi
        png_single = _make_digit_png("5")
        b64_single = "data:image/png;base64," + base64.b64encode(png_single).decode()
        client.post(f"{API}/predict", json={"image_base64": b64_single, "source": "canvas"})

        png_multi = _make_multidigit_png("34")
        b64_multi = "data:image/png;base64," + base64.b64encode(png_multi).decode()
        client.post(f"{API}/predict/multi", json={"image_base64": b64_multi, "source": "canvas"})

        # Clear multi
        r = client.delete(f"{API}/history/multi")
        assert r.status_code == 200
        assert "deleted" in r.json()

        multi_h = client.get(f"{API}/history/multi").json()
        assert multi_h == []

        single_h = client.get(f"{API}/history").json()
        assert len(single_h) >= 1, "single history should be untouched"
