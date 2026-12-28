FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/__init__.py src/vi_preprocess.py src/db.py src/
COPY api/ api/
COPY models/ models/

ENV MODEL_BACKEND=auto \
    XGB_MODEL_PATH=models/xgb.pkl \
    ONNX_MODEL_DIR=models/visobert_onnx \
    DATABASE_URL=sqlite:///data/app.db \
    PORT=8000

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
