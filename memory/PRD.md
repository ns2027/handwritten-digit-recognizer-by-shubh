# MNIST Vision — Handwritten Digit Recognizer

## Problem statement
"I want you to make handwritten digit recognizer with UI based professional look using this kaggle database" (Kaggle Digit Recognizer / MNIST).

## User choices
- Pre-trained model approach
- Both drawing canvas and image upload
- Recognition + probability chart + history
- Professional design (default → Swiss / Brutalist light theme)

## Architecture
- **Backend**: FastAPI + PyTorch 2.2.2 CPU. A compact CNN (`DigitCNN`, ~122K params) trained locally on MNIST (60k train / 10k test). Weights persisted at `/app/backend/ml/weights/digit_cnn.pt`, metadata in `meta.json`.
- **Frontend**: React + TailwindCSS + shadcn primitives. Single bento-grid page (`/app/frontend/src/pages/DigitRecognizer.jsx`) with drawing canvas, upload, prediction + probability chart, model info, history.
- **DB**: MongoDB (`predictions` collection) — stores id, predicted_digit, confidence, probabilities, thumbnail, source, created_at.

## API endpoints
- `GET /api/` — service status
- `GET /api/model-info` — architecture + test accuracy (0.9866)
- `POST /api/predict` — body `{image_base64, source}` → PredictionRecord
- `POST /api/predict/upload` — multipart file upload → PredictionRecord
- `GET /api/history?limit=N` — last N predictions
- `DELETE /api/history` — wipe history

## Implemented (2026-02 / initial MVP)
- DigitCNN PyTorch architecture + training script (2 epochs → 98.66% test acc)
- Model loader + MNIST-style preprocessing (auto-invert light bg, crop-to-bbox, 20px resize + 28×28 pad, normalize)
- All 6 API endpoints with pydantic models; MongoDB persistence (UUIDs, ISO datetimes, no `_id` leakage)
- Drawing canvas with mouse + touch, thick black strokes on white
- Image upload / drag-drop
- Probability bar chart (0–9) with accent highlight on top class
- History panel with thumbnails + source + confidence
- Model info card (live architecture + metrics)
- Brutalist/Swiss UI (Outfit headings + JetBrains Mono body, red accent #E63946, hard shadows)
- Full `data-testid` coverage; Toast feedback via Sonner
- Backend + Frontend tests pass 100% (iteration_1.json)

## Backlog
- **P1**: Deeper training (5–10 epochs, data augmentation) to push above 99.4%
- **P1**: Pagination for history; per-user history
- **P2**: Live prediction as the user draws (debounced)
- **P2**: Exportable model card / downloadable weights
- **P2**: Multi-digit recognition (segment + classify each)
- **P2**: Dark mode toggle
- **P3**: User accounts + leaderboard (fastest correct prediction?)
