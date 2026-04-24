# MNIST Vision — Flowcharts

All diagrams use [Mermaid](https://mermaid.js.org/) and render natively in GitHub / VS Code
(install *Markdown Preview Mermaid Support* extension).

---

## 1. System architecture

Shows how the three containers talk to each other and where the CNN weights & MongoDB live.

```mermaid
flowchart LR
  subgraph Browser["🖥  Browser (localhost:3000)"]
    UI["React UI\n(DigitRecognizer.jsx)"]
    CANVAS["Drawing canvas\n(mouse / touch)"]
    UPLOAD["Upload / drag-drop"]
    CHART["Probability chart\n+ history tabs"]
  end

  subgraph Frontend["📦  mnist-frontend (nginx)"]
    BUNDLE["Static React bundle\nREACT_APP_BACKEND_URL\nbaked at build"]
  end

  subgraph Backend["📦  mnist-backend (FastAPI)"]
    API["/api routes\n• /predict\n• /predict/multi\n• /history\n• /model-info/"]
    INF["inference.py\nPIL + numpy + scipy"]
    CNN["DigitCNN\n(PyTorch)"]
    WEIGHTS[("ml/weights/\ndigit_cnn.pt")]
  end

  subgraph Mongo["📦  mnist-mongo"]
    COL_S[("predictions")]
    COL_M[("multi_predictions")]
  end

  CANVAS --> UI
  UPLOAD --> UI
  UI -- HTTPS JSON / multipart --> API
  API --> INF
  INF --> CNN
  CNN --> WEIGHTS
  API <-. async motor .-> COL_S
  API <-. async motor .-> COL_M
  API -- JSON response --> UI
  UI --> CHART

  Browser -. serves .- Frontend
```

---

## 2. End-to-end single-digit prediction

What happens from the moment the user clicks **Recognize digit**.

```mermaid
flowchart TD
  START(["User clicks\n'Recognize digit'"]) --> EMPTY{"Canvas\nempty?"}
  EMPTY -- yes --> TOAST_E[/"Toast: 'Draw a digit first'"/] --> END1(["⤵"])
  EMPTY -- no --> READY{"modelReady?"}
  READY -- no --> TOAST_W[/"Toast: 'Model warming up'"/] --> END1
  READY -- yes --> SNAP["canvas.toDataURL('image/png')"]
  SNAP --> POST["POST /api/predict\n{ image_base64, source }"]
  POST --> DECODE["inference._decode_b64_image"]
  DECODE --> PREPROC["_preprocess:\n• grayscale\n• auto-invert if light bg\n• crop bbox → resize 20px → pad 28×28\n• normalize (μ=0.131 σ=0.308)"]
  PREPROC --> FORWARD["CNN forward pass"]
  FORWARD --> SOFTMAX["softmax → argmax\ndigit, confidence, probs[10]"]
  SOFTMAX --> THUMB["Build 56×56 thumbnail\n(data-URL PNG)"]
  THUMB --> SAVE["Mongo.predictions.insert_one"]
  SAVE --> RESP["Return PredictionRecord JSON"]
  RESP --> UI_UPD["UI: digit, confidence,\nprobability bars, history row"]
  UI_UPD --> END2(["✓"])
```

---

## 3. Multi-digit prediction & segmentation

Where the "recognise two-/three-digit numbers" magic happens.

```mermaid
flowchart TD
  IN(["Canvas image\n(e.g. '347')"]) --> NORM["Grayscale +\nauto-invert"]
  NORM --> BIN["Threshold > 30\n→ binary mask"]
  BIN --> LABEL["scipy.ndimage.label\n(connected components)"]
  LABEL --> FILTER["Drop blobs < min_area\n(noise filter)"]
  FILTER --> SORT["Sort components\nleft → right by x₀"]
  SORT --> MERGE{"Adjacent blobs\nhorizontally overlap\n≥ 40%?"}
  MERGE -- yes --> UNION["Merge bboxes\n(re-joins split strokes\nin 4, 5, i …)"]
  MERGE -- no --> KEEP["Keep as separate digit"]
  UNION --> LOOP
  KEEP --> LOOP[["For each bbox"]]
  LOOP --> CROP["Crop + pad region\n(12% margin)"]
  CROP --> MNIST["Resize → 28×28\n+ MNIST normalize"]
  MNIST --> CLS["DigitCNN → softmax"]
  CLS --> PUSH["Append\n{digit, conf, probs, bbox, thumb}"]
  PUSH --> DONE{"More bboxes?"}
  DONE -- yes --> LOOP
  DONE -- no --> COMPOSE["Concatenate digits\n→ composite_number '347'"]
  COMPOSE --> OVERALL["overall_confidence\n= mean(conf_i)"]
  OVERALL --> RESP(["MultiPredictionRecord\n{composite_number,\n digits[], overall_confidence}"])
```

---

## 4. CNN architecture (`DigitCNN`)

```mermaid
flowchart LR
  IN[/"Input\n1 × 28 × 28"/] --> C1["Conv2d(1→32, 3×3, pad=1)"]
  C1 --> R1["ReLU"]
  R1 --> P1["MaxPool(2×2)\n32 × 14 × 14"]
  P1 --> C2["Conv2d(32→64, 3×3, pad=1)"]
  C2 --> R2["ReLU"]
  R2 --> P2["MaxPool(2×2)\n64 × 7 × 7"]
  P2 --> D1["Dropout(0.25)"]
  D1 --> FLAT["Flatten\n3136"]
  FLAT --> F1["Linear(3136→128)"]
  F1 --> R3["ReLU"]
  R3 --> D2["Dropout(0.5)"]
  D2 --> F2["Linear(128→10)"]
  F2 --> OUT[/"logits\n10"/]

  classDef conv fill:#111,color:#fff,stroke:#111;
  classDef pool fill:#fff,color:#111,stroke:#111,stroke-dasharray:4;
  classDef drop fill:#f3f3f3,color:#111,stroke:#999,stroke-dasharray:2;
  classDef fc   fill:#E63946,color:#fff,stroke:#E63946;
  class C1,C2 conv
  class P1,P2 pool
  class D1,D2 drop
  class F1,F2 fc
```

~122K parameters · trained for 2 epochs on MNIST · **98.66% test accuracy**.

---

## 5. Training lifecycle (`ml/train.py`)

```mermaid
flowchart TD
  RUN(["python ml/train.py"]) --> DL["Download MNIST\n(torchvision → ml/data/)"]
  DL --> LOADER["DataLoader\ntrain_bs=128, test_bs=1000"]
  LOADER --> INIT["Init DigitCNN\n+ Adam(lr=1e-3)\n+ CrossEntropyLoss"]
  INIT --> EPOCH[["for epoch in 1..EPOCHS"]]
  EPOCH --> FWD["forward → loss → backward → step"]
  FWD --> EVAL["Evaluate on test set"]
  EVAL --> NEXT{"More epochs?"}
  NEXT -- yes --> EPOCH
  NEXT -- no --> FINAL["Final test accuracy"]
  FINAL --> SAVE["torch.save → weights/digit_cnn.pt\nmeta.json (arch, acc, …)"]
  SAVE --> DONE(["✓ ready for inference"])
```

---

## 6. Frontend UI state machine

```mermaid
stateDiagram-v2
  [*] --> Idle : page load
  Idle --> Drawing : mousedown / touchstart on canvas
  Drawing --> Idle : mouseup / touchend
  Idle --> Uploading : click upload / drop file

  Idle --> Predicting : click 'Recognize digit'
  Drawing --> Predicting : click 'Recognize digit'
  Uploading --> Predicting : file selected

  Predicting --> SingleResult : mode == 'single' ✓
  Predicting --> MultiResult  : mode == 'multi'  ✓
  Predicting --> Error        : network / 4xx / 5xx

  SingleResult --> Idle : new drawing / mode toggle
  MultiResult  --> MultiResult : click another segment
  MultiResult  --> Idle : new drawing / mode toggle
  Error --> Idle : dismiss toast
```

---

## 7. Docker-compose runtime

```mermaid
flowchart LR
  subgraph HOST["🖥  Docker host"]
    direction TB
    NET(("bridge network\nmnist-vision_default"))
    VOL1[("mongo_data")]
    VOL2[("backend_weights")]
    VOL3[("backend_data")]
  end

  M["mongo:7\n:27017"]
  B["backend\nuvicorn :8001\n(python 3.11-slim\n+ torch cpu)"]
  F["frontend\nnginx :3000\n(react build)"]

  M --- VOL1
  B --- VOL2
  B --- VOL3

  M --- NET
  B --- NET
  F --- NET

  B -- "mongodb://mongo:27017" --> M

  USER(["👤 User"]) --> F
  USER --> B
```

- `backend_weights` volume → persisted across container rebuilds (no re-training each run).
- `mongo_data` volume → predictions survive `docker compose down`; wiped only with `-v`.

---

_Last updated: 2026-02 · see `/app/README.md` for setup & `/app/.github/workflows/ci.yml` for CI pipeline._
