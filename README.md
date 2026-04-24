# MNIST Vision — Handwritten Digit Recognizer

A professional handwritten digit recognizer powered by a custom **PyTorch CNN** (98.66% test accuracy on MNIST), with a **React + Tailwind** front-end in a Swiss / Brutalist light aesthetic. Supports both **single-digit** classification and **multi-digit number recognition** (segments the canvas into individual digits, classifies each, returns the composite number).

![tech](https://img.shields.io/badge/backend-FastAPI%20%2B%20PyTorch-111111?style=flat-square)
![tech](https://img.shields.io/badge/frontend-React%20%2B%20Tailwind-E63946?style=flat-square)
![tech](https://img.shields.io/badge/db-MongoDB-111111?style=flat-square)

---

## Features

- 🖌 **Drawing canvas** (mouse + touch) with thick black strokes on white
- 📁 **Image upload** (drag & drop or file picker)
- 🔢 **Single-digit mode** — predicted digit, confidence, full 0–9 probability bar chart
- 🧮 **Multi-digit mode** — composite number (e.g., `347`, `1729`), per-digit confidence, clickable segment thumbnails to inspect each digit's probabilities
- 🗂 **Prediction history** — dual-tab ledger (Single / Multi) backed by MongoDB
- 🤖 **Model card** — live architecture, framework, optimizer, training stats, and test accuracy

---

## Project structure

```
mnist-vision/
├── backend/                          # FastAPI + PyTorch service
│   ├── server.py                     # API routes
│   ├── requirements.txt              # Python deps
│   ├── .env                          # MONGO_URL, DB_NAME, CORS_ORIGINS
│   └── ml/
│       ├── __init__.py
│       ├── model.py                  # DigitCNN architecture
│       ├── inference.py              # preprocessing + classification + multi-digit segmentation
│       ├── train.py                  # one-shot MNIST training script
│       └── weights/
│           ├── digit_cnn.pt          # trained weights (created by train.py)
│           └── meta.json             # accuracy + training metadata
└── frontend/                         # React + Tailwind UI
    ├── package.json
    ├── tailwind.config.js
    ├── postcss.config.js
    ├── .env                          # REACT_APP_BACKEND_URL
    ├── public/index.html
    └── src/
        ├── index.js
        ├── index.css                 # Brutalist theme + Outfit & JetBrains Mono fonts
        ├── App.js
        ├── lib/utils.js
        ├── components/
        │   ├── DrawingCanvas.jsx
        │   ├── ProbabilityChart.jsx
        │   └── ui/                   # shadcn primitives (sonner.jsx is used)
        └── pages/
            └── DigitRecognizer.jsx   # main page (bento grid layout)
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10 or 3.11 | `python --version` |
| Node.js | 18+ | `node --version` |
| Yarn | latest | `npm install -g yarn` |
| MongoDB | 6+ (local) **or** MongoDB Atlas (free cloud) | |
| VS Code (recommended) | latest | extensions: Python, ESLint, Tailwind CSS IntelliSense |

---

## Step-by-step setup

### 1. Clone the project

```bash
git clone <your-repo-url> mnist-vision
cd mnist-vision
code .
```

### 2. Start MongoDB

**Local install:**
```bash
# macOS (Homebrew)
brew services start mongodb-community

# Linux
sudo systemctl start mongod

# Windows: typically runs as a service after install
```

**Or use MongoDB Atlas (cloud, free tier):** create a cluster, copy the connection string, paste it into `backend/.env` (next step).

Verify MongoDB is up:
```bash
mongosh --eval "db.runCommand({ ping: 1 })"
# → { ok: 1 }
```

### 3. Configure backend env

Edit `backend/.env`:
```env
MONGO_URL="mongodb://localhost:27017"
DB_NAME="mnist_vision"
CORS_ORIGINS="http://localhost:3000"
```
(Replace `MONGO_URL` with your Atlas URI if using cloud.)

### 4. Backend — install, train, run

Open a terminal in VS Code (`Ctrl+`` ` / `Cmd+`` `):

```bash
cd backend

# create virtualenv
python -m venv .venv
# activate (macOS / Linux)
source .venv/bin/activate
# activate (Windows PowerShell)
# .venv\Scripts\Activate.ps1

# install Python deps
pip install --upgrade pip
pip install -r requirements.txt

# (Skip if weights/digit_cnn.pt already exists) train the CNN — ~3-5 min on CPU
python ml/train.py
# or shorter:   EPOCHS=2 python ml/train.py

# run the FastAPI server
uvicorn server:app --reload --host 0.0.0.0 --port 8001
```

You should see in the logs:
```
INFO:     Uvicorn running on http://0.0.0.0:8001
... mnist_vision :: Model weights loaded successfully.
```

Smoke-test from another terminal:
```bash
curl http://localhost:8001/api/
# → {"service":"mnist-vision","model_ready":true}

curl http://localhost:8001/api/model-info
# → JSON with architecture, framework, test_accuracy, …
```

### 5. Configure frontend env

Edit `frontend/.env`:
```env
REACT_APP_BACKEND_URL=http://localhost:8001
WDS_SOCKET_PORT=3000
```

### 6. Frontend — install, run

In a **new** VS Code terminal (keep the backend running in the other one):

```bash
cd frontend
yarn install
yarn start
```

The browser opens to `http://localhost:3000` showing **MNIST Vision**.

### 7. Try it out

1. **Single mode (default)** — draw a digit → click **Recognize digit** → see prediction + bar chart + history entry.
2. Click the **MULTI-DIGIT** toggle (top of canvas card) → draw `47` or `123` with **clear gaps between digits** → click **Recognize number** → composite number + per-digit thumbnails + overall confidence.
3. Click any segment thumbnail → the probability chart updates to that digit.
4. Switch **History** tabs (`Single ⇄ Multi`); the trash icon clears the active tab only.
5. **Upload** an image of handwritten digits via drag-drop or the upload button.

---

## API reference

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/` | Service status + model_ready flag |
| `GET`  | `/api/model-info` | Architecture, framework, test accuracy, training stats |
| `POST` | `/api/predict` | Single-digit prediction; body: `{ image_base64, source }` |
| `POST` | `/api/predict/upload` | Single-digit prediction (multipart file) |
| `GET`  | `/api/history?limit=N` | Recent single-digit predictions |
| `DELETE` | `/api/history` | Clear single-digit history |
| `POST` | `/api/predict/multi` | **Multi-digit** prediction (composite number); body: `{ image_base64, source }` |
| `POST` | `/api/predict/multi/upload` | **Multi-digit** prediction (multipart file) |
| `GET`  | `/api/history/multi?limit=N` | Recent multi-digit predictions |
| `DELETE` | `/api/history/multi` | Clear multi-digit history |

---

## Architecture notes

**`DigitCNN`** — compact convolutional network trained on the MNIST dataset (60k train / 10k test images):

```
Conv(1→32, 3x3) → ReLU → MaxPool(2)
  → Conv(32→64, 3x3) → ReLU → MaxPool(2) → Dropout(0.25)
  → Flatten → FC(3136→128) → ReLU → Dropout(0.5)
  → FC(128→10)
```
≈ **122K parameters · 98.66% test accuracy after 2 epochs**.

**Single-digit pipeline**: decode image → grayscale → auto-invert if light background → crop to non-background bounding box → resize longest side to 20px → centre-pad to 28×28 → MNIST-normalize → CNN → softmax.

**Multi-digit pipeline**: same normalisation → threshold → `scipy.ndimage.label` connected components → discard tiny noise → merge components with ≥40% horizontal overlap (handles disconnected `5`, `4`, `i`-style strokes) → sort left-to-right → run each region through the single-digit pipeline → concatenate predictions.

---

## Optional — VS Code launch config

Create `.vscode/launch.json` for one-key backend debugging (F5):

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "FastAPI: backend",
      "type": "python",
      "request": "launch",
      "module": "uvicorn",
      "args": ["server:app", "--reload", "--port", "8001"],
      "cwd": "${workspaceFolder}/backend",
      "envFile": "${workspaceFolder}/backend/.env"
    }
  ]
}
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `model_ready: false` after start | Run `python ml/train.py` once — weights file missing |
| `KeyError: 'MONGO_URL'` | Run uvicorn from inside `backend/`, or set the env var manually |
| CORS errors in browser console | `CORS_ORIGINS` in `backend/.env` must contain `http://localhost:3000`; restart backend |
| numpy 2.x crash when importing torch | `pip install "numpy<2"` |
| MongoDB connection refused | Make sure `mongod` is running (Step 2) or your Atlas URI is correct |
| Port 8001 in use | Use a different `--port` and update `REACT_APP_BACKEND_URL` to match |

---

## Roadmap

- [ ] Train deeper (5–10 epochs + augmentation) → push past 99.4%
- [ ] Auto-detect mode (segment first, decide single vs multi automatically)
- [ ] Live "predict-as-you-draw" with debounce
- [ ] Handwritten-math mode (`12+34=`, `7×8=` → auto-evaluate)
- [ ] Strip thumbnails from stored multi-prediction docs to keep MongoDB lean
- [ ] Per-user prediction history + simple auth
- [ ] Dark-mode toggle

---

## License

MIT — feel free to use, modify, and share.

---

## 🐳 Run everything with Docker (one command)

If you'd rather not install Python, Node, or MongoDB locally, just run:

```bash
docker compose up --build
```

That builds three containers:

| Container | Port | What it does |
|-----------|------|--------------|
| `mnist-mongo` | `27017` | MongoDB 7 with a persistent volume |
| `mnist-backend` | `8001` | FastAPI + PyTorch CNN. **First launch trains the model (~3-5 min on CPU)** then starts the API. Weights are saved to a docker volume — subsequent launches start instantly. |
| `mnist-frontend` | `3000` | Production React build served by nginx |

Open **http://localhost:3000** when the logs say the backend is ready (`Uvicorn running on http://0.0.0.0:8001`).

### Useful commands

```bash
# Run in the background
docker compose up -d --build

# Tail logs
docker compose logs -f backend

# Stop everything
docker compose down

# Stop AND wipe MongoDB + trained weights
docker compose down -v

# Rebuild only after code changes
docker compose build backend && docker compose up -d backend
```

### Files added for Docker

```
docker-compose.yml          ← orchestrates mongo + backend + frontend
backend/Dockerfile          ← python:3.11-slim + torch CPU + uvicorn
backend/.dockerignore
frontend/Dockerfile         ← multi-stage: node build → nginx serve
frontend/nginx.conf         ← SPA fallback + asset caching
frontend/.dockerignore
```

> **Note:** `REACT_APP_BACKEND_URL=http://localhost:8001` is baked in at build time because the React bundle runs in your **browser** (not the container), so it must reach the backend through the host-published port. If you change the backend port, update both `docker-compose.yml` (`backend.ports` and `frontend.build.args.REACT_APP_BACKEND_URL`) and rebuild.

---

## 🤖 Continuous Integration (GitHub Actions)

The repo ships with `.github/workflows/ci.yml` that runs on every push / PR to `main` or `master`:

| Job | What it does |
|-----|--------------|
| **lint-backend** | `ruff check backend` — catches Python syntax & style issues |
| **lint-frontend** | `eslint src/**/*.{js,jsx}` (report-only for now) |
| **docker-build** | Builds both `backend` and `frontend` Docker images in parallel using BuildKit + GHA cache |
| **smoke-test** | `docker compose up`, waits for `/api/` to respond, hits `/api/model-info`, tears down |

No secrets needed — everything runs in the public runner. Add `IMAGE_REGISTRY` secrets later if you want to push the images to GHCR / Docker Hub.

---

## 🗺 Flowcharts & diagrams

See **[`docs/flowchart.md`](docs/flowchart.md)** for Mermaid diagrams of:

1. System architecture (browser ↔ frontend ↔ backend ↔ MongoDB)
2. Single-digit prediction pipeline
3. Multi-digit segmentation & classification flow
4. DigitCNN architecture
5. Training lifecycle (`ml/train.py`)
6. Frontend UI state machine
7. Docker-compose runtime topology

They render automatically on GitHub, or in VS Code with the *Markdown Preview Mermaid Support* extension.
