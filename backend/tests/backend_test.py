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
