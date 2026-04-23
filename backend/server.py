"""FastAPI app: MNIST digit recognizer with drawing/upload + history."""
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.cors import CORSMiddleware

from ml import inference

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

app = FastAPI(title="MNIST Vision API")
api_router = APIRouter(prefix="/api")

logger = logging.getLogger("mnist_vision")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")


# ---------------- Models ----------------
class PredictIn(BaseModel):
    image_base64: str = Field(..., description="Data URL or raw base64-encoded PNG/JPEG")
    source: Optional[str] = Field("canvas", description="'canvas' or 'upload'")


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    predicted_digit: int
    confidence: float
    probabilities: List[float]
    thumbnail: str  # data URL
    source: str  # "canvas" | "upload"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DigitSegment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    digit: int
    confidence: float
    probabilities: List[float]
    bbox: List[int]  # [x, y, w, h]
    thumbnail: str


class MultiPredictionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    composite_number: str
    overall_confidence: float
    digits: List[DigitSegment]
    thumbnail: str
    source: str  # "canvas" | "upload"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ModelInfo(BaseModel):
    ready: bool
    architecture: str
    framework: str
    input_shape: str
    test_accuracy: Optional[float] = None
    train_samples: Optional[int] = None
    test_samples: Optional[int] = None
    epochs: Optional[int] = None
    optimizer: Optional[str] = None
    normalization: Optional[str] = None


# ---------------- Routes ----------------
@api_router.get("/")
async def root():
    return {"service": "mnist-vision", "model_ready": inference.is_ready()}


@api_router.get("/model-info", response_model=ModelInfo)
async def model_info():
    meta = inference.get_meta()
    return ModelInfo(
        ready=meta.get("ready", False),
        architecture=meta.get("architecture", ""),
        framework=meta.get("framework", ""),
        input_shape=meta.get("input_shape", "1x28x28 grayscale"),
        test_accuracy=meta.get("test_accuracy"),
        train_samples=meta.get("train_samples"),
        test_samples=meta.get("test_samples"),
        epochs=meta.get("epochs"),
        optimizer=meta.get("optimizer"),
        normalization=meta.get("normalization"),
    )


async def _save_record(record: PredictionRecord) -> None:
    doc = record.model_dump()
    doc["created_at"] = doc["created_at"].isoformat()
    await db.predictions.insert_one(doc)


@api_router.post("/predict", response_model=PredictionRecord)
async def predict(payload: PredictIn):
    if not inference.is_ready():
        raise HTTPException(status_code=503, detail="Model is still warming up. Try again shortly.")
    try:
        digit, confidence, probs, thumb = inference.predict_from_base64(payload.image_base64)
    except Exception as exc:  # noqa: BLE001
        logger.exception("predict failed")
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    record = PredictionRecord(
        predicted_digit=digit,
        confidence=confidence,
        probabilities=probs,
        thumbnail=thumb,
        source=payload.source or "canvas",
    )
    await _save_record(record)
    return record


@api_router.post("/predict/upload", response_model=PredictionRecord)
async def predict_upload(file: UploadFile = File(...)):
    if not inference.is_ready():
        raise HTTPException(status_code=503, detail="Model is still warming up. Try again shortly.")
    raw = await file.read()
    try:
        digit, confidence, probs, thumb = inference.predict_from_bytes(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    record = PredictionRecord(
        predicted_digit=digit,
        confidence=confidence,
        probabilities=probs,
        thumbnail=thumb,
        source="upload",
    )
    await _save_record(record)
    return record


@api_router.get("/history", response_model=List[PredictionRecord])
async def get_history(limit: int = 20):
    limit = max(1, min(limit, 100))
    cursor = db.predictions.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    items = await cursor.to_list(limit)
    for it in items:
        if isinstance(it.get("created_at"), str):
            it["created_at"] = datetime.fromisoformat(it["created_at"])
    return items


@api_router.delete("/history")
async def clear_history():
    result = await db.predictions.delete_many({})
    return {"deleted": result.deleted_count}


# -------- Multi-digit endpoints --------
async def _save_multi_record(record: MultiPredictionRecord) -> None:
    doc = record.model_dump()
    doc["created_at"] = doc["created_at"].isoformat()
    await db.multi_predictions.insert_one(doc)


@api_router.post("/predict/multi", response_model=MultiPredictionRecord)
async def predict_multi(payload: PredictIn):
    if not inference.is_ready():
        raise HTTPException(status_code=503, detail="Model is still warming up. Try again shortly.")
    try:
        result = inference.predict_multi_from_base64(payload.image_base64)
    except Exception as exc:  # noqa: BLE001
        logger.exception("predict_multi failed")
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    record = MultiPredictionRecord(
        composite_number=result["composite_number"],
        overall_confidence=result["overall_confidence"],
        digits=[DigitSegment(**d) for d in result["digits"]],
        thumbnail=result["thumbnail"],
        source=payload.source or "canvas",
    )
    await _save_multi_record(record)
    return record


@api_router.post("/predict/multi/upload", response_model=MultiPredictionRecord)
async def predict_multi_upload(file: UploadFile = File(...)):
    if not inference.is_ready():
        raise HTTPException(status_code=503, detail="Model is still warming up. Try again shortly.")
    raw = await file.read()
    try:
        result = inference.predict_multi_from_bytes(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    record = MultiPredictionRecord(
        composite_number=result["composite_number"],
        overall_confidence=result["overall_confidence"],
        digits=[DigitSegment(**d) for d in result["digits"]],
        thumbnail=result["thumbnail"],
        source="upload",
    )
    await _save_multi_record(record)
    return record


@api_router.get("/history/multi", response_model=List[MultiPredictionRecord])
async def get_multi_history(limit: int = 20):
    limit = max(1, min(limit, 100))
    cursor = db.multi_predictions.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    items = await cursor.to_list(limit)
    for it in items:
        if isinstance(it.get("created_at"), str):
            it["created_at"] = datetime.fromisoformat(it["created_at"])
    return items


@api_router.delete("/history/multi")
async def clear_multi_history():
    result = await db.multi_predictions.delete_many({})
    return {"deleted": result.deleted_count}


# ---------------- Lifecycle ----------------
@app.on_event("startup")
async def _on_startup():
    loaded = inference.load_model()
    if loaded:
        logger.info("Model weights loaded successfully.")
    else:
        logger.warning(
            "Model weights not found at %s. Run `python ml/train.py` to train.",
            inference.WEIGHTS_PATH,
        )


@app.on_event("shutdown")
async def _on_shutdown():
    client.close()


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
