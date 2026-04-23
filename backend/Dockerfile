FROM python:3.11-slim

WORKDIR /app

# System deps needed by Pillow / numpy / torch wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Torch wheels are huge — install CPU-only build from the official index
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 8001

# If weights are missing on first launch, train the CNN once then start the server.
# Subsequent launches reuse the persisted weights from the docker volume.
CMD ["sh", "-c", "if [ ! -f ml/weights/digit_cnn.pt ]; then echo '[entrypoint] training model (first run, ~3-5 min)…' && python ml/train.py; fi && uvicorn server:app --host 0.0.0.0 --port 8001"]
