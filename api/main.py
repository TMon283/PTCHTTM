"""Production FastAPI Inference Service for Vietnamese Sentiment & Topic Analysis.

Features:
- Loads model ONCE at startup via FastAPI `lifespan` (never per request; safe for unit tests)
- Supports BOTH `xgboost` (`models/xgb.pkl`, ready now) and `onnx` (`models/visobert_onnx/`,
  ready once Transformer ONNX stage is run by Model team member)
- Eliminates Training-Serving Skew by importing canonical `src.vi_preprocess.preprocess`
  and reading `aspects`, `sent_labels`, `topic_thresholds`, `preprocess_mode` from artifact metadata
- Strict Pydantic v2 validation: strips whitespace, rejects empty/punctuation-only reviews,
  enforces per-item length limits on `/batch-predict` (DoS/OOM protection)
- Persists predictions and user feedback to SQLite/PostgreSQL via `src.db`
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints, field_validator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.db import get_summary_stats, init_db, log_feedback, log_prediction
from src.vi_preprocess import normalize, preprocess

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [api] %(message)s",
)
logger = logging.getLogger("review_api")

NonEmptyReview = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class ModelRuntime:
    """Unified inference wrapper supporting XGBoost pickle and ONNX Runtime Transformer."""

    def __init__(self):
        self.backend: str = "unloaded"
        self.model_version: str = "unknown"
        self.aspects: list[str] = []
        self.sent_labels: list[str] = ["tiêu cực", "trung tính", "tích cực"]
        self.topic_thresholds: np.ndarray = np.array([])
        self.preprocess_mode: str = "seg"
        # Backend-specific handles
        self._vec = None
        self._sent_clf = None
        self._topic_clfs = None
        self._ort_sess = None
        self._tok = None
        self._max_len: int = 128

    @staticmethod
    def has_valid_onnx(onnx_dir: str) -> bool:
        meta_path = os.path.join(onnx_dir, "metadata.json")
        if not os.path.exists(meta_path):
            return False
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            return os.path.exists(os.path.join(onnx_dir, meta.get("onnx_file", "")))
        except Exception:
            return False

    def load(self) -> None:
        backend = os.environ.get("MODEL_BACKEND", "auto").lower()
        onnx_dir = os.environ.get("ONNX_MODEL_DIR", "models/visobert_onnx")
        xgb_path = os.environ.get("XGB_MODEL_PATH", "models/xgb.pkl")

        if backend in ("onnx", "auto") and self.has_valid_onnx(onnx_dir):
            self._load_onnx(onnx_dir)
        elif os.path.exists(xgb_path):
            self._load_xgboost(xgb_path)
        else:
            raise FileNotFoundError(
                f"No model artifact found (checked ONNX '{onnx_dir}' and XGBoost '{xgb_path}'). "
                "Run `python src/run_experiments.py` first."
            )

        # Warm up tokenizer / underthesea once at startup so first HTTP call is fast
        preprocess("khởi động hệ thống", use_segment=(self.preprocess_mode == "seg"))
        logger.info("Loaded model backend=%s version=%s aspects=%d", self.backend, self.model_version, len(self.aspects))

    def _load_xgboost(self, path: str) -> None:
        with open(path, "rb") as f:
            art = pickle.load(f)
        self.backend = "xgboost"
        self._vec = art["vectorizer"]
        self._sent_clf = art["sent_clf"]
        self._topic_clfs = art["topic_clfs"]
        self.aspects = list(art["aspects"])
        self.sent_labels = list(art["sent_labels"])
        self.topic_thresholds = np.array(art["topic_thresholds"], dtype=np.float32)
        self.preprocess_mode = str(art.get("preprocess_mode", "seg"))
        self.model_version = str(art.get("model_version", os.path.basename(path)))

    def _load_onnx(self, out_dir: str) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        with open(os.path.join(out_dir, "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "4"))
        opts.inter_op_num_threads = 1
        self._ort_sess = ort.InferenceSession(
            os.path.join(out_dir, meta["onnx_file"]),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._tok = AutoTokenizer.from_pretrained(out_dir)
        self.backend = "onnx"
        self.aspects = list(meta["aspects"])
        self.sent_labels = list(meta["sent_labels"])
        self.topic_thresholds = np.array(meta["topic_thresholds"], dtype=np.float32)
        self.preprocess_mode = str(meta.get("preprocess_mode", "norm"))
        self._max_len = int(meta.get("max_len", 128))
        self.model_version = str(meta.get("model_version", "visobert-onnx"))

    def predict(self, texts: list[str]) -> list[dict]:
        use_seg = self.preprocess_mode == "seg"
        cleaned = [preprocess(t, use_segment=use_seg) for t in texts]
        if self.backend == "xgboost":
            X = self._vec.transform(cleaned)
            sent_probs = self._sent_clf.predict_proba(X)
            topic_probs = np.column_stack([est.predict_proba(X)[:, 1] for est in self._topic_clfs])
        elif self.backend == "onnx":
            enc = self._tok(
                cleaned,
                truncation=True,
                max_length=self._max_len,
                padding=True,
                return_tensors="np",
            )
            sl, tl = self._ort_sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )
            sl_exp = np.exp(sl - sl.max(axis=-1, keepdims=True))
            sent_probs = sl_exp / sl_exp.sum(axis=-1, keepdims=True)
            topic_probs = 1.0 / (1.0 + np.exp(-tl))
        else:
            raise RuntimeError("Model runtime is not loaded.")

        results = []
        for sp, tp in zip(sent_probs, topic_probs):
            s_idx = int(np.argmax(sp))
            detected = [
                a for a, prob, th in zip(self.aspects, tp, self.topic_thresholds) if float(prob) >= float(th)
            ]
            results.append(
                {
                    "sentiment": self.sent_labels[s_idx],
                    "confidence": round(float(sp[s_idx]), 4),
                    "aspects": detected,
                    "model_version": self.model_version,
                }
            )
        return results


runtime = ModelRuntime()
db_session_factory = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global db_session_factory
    db_session_factory = init_db()
    if runtime.backend == "unloaded":
        runtime.load()
    yield


app = FastAPI(
    title="Vietnamese Review Sentiment & Topic API",
    description="Microservice phân tích cảm xúc (3 lớp) và khía cạnh/chủ đề (đa nhãn) đánh giá sản phẩm tiếng Việt.",
    version="1.1.0",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_meaningful_text(v: str) -> str:
    if not normalize(v).strip():
        raise ValueError("Nội dung đánh giá không chứa từ ngữ hoặc biểu tượng cảm xúc hợp lệ sau khi làm sạch.")
    return v


class ReviewRequest(BaseModel):
    text: NonEmptyReview
    source: str = Field(default="api", max_length=32)
    product_name: str = Field(default="Đánh giá trực tiếp", max_length=256)

    @field_validator("text")
    @classmethod
    def check_meaningful(cls, v: str) -> str:
        return _validate_meaningful_text(v)


class BatchReviewRequest(BaseModel):
    texts: list[NonEmptyReview] = Field(min_length=1, max_length=200)
    source: str = Field(default="api_batch", max_length=32)

    @field_validator("texts")
    @classmethod
    def check_each_meaningful(cls, items: list[str]) -> list[str]:
        for idx, t in enumerate(items):
            if not normalize(t).strip():
                raise ValueError(f"Phần tử thứ {idx} không chứa nội dung hợp lệ sau khi làm sạch.")
        return items


class FeedbackRequest(BaseModel):
    prediction_id: int | None = None
    original_text: NonEmptyReview
    predicted_sentiment: str = Field(min_length=1, max_length=32)
    corrected_sentiment: str = Field(pattern="^(tiêu cực|trung tính|tích cực)$")
    predicted_aspects: list[str] = Field(default_factory=list)
    corrected_aspects: list[str] = Field(default_factory=list)
    note: str = Field(default="", max_length=1000)


@app.get("/health")
def health():
    return {
        "status": "ok" if runtime.backend != "unloaded" else "degraded",
        "backend": runtime.backend,
        "model_version": runtime.model_version,
        "num_aspects": len(runtime.aspects),
    }


@app.get("/stats")
def stats():
    if db_session_factory is None:
        raise HTTPException(status_code=503, detail="Database not initialized.")
    return get_summary_stats(db_session_factory)


@app.post("/predict")
def predict_one(req: ReviewRequest):
    t0 = time.perf_counter()
    try:
        out = runtime.predict([req.text])[0]
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    pred_id = None
    if db_session_factory is not None:
        pred_id = log_prediction(
            db_session_factory,
            content=req.text,
            sentiment=out["sentiment"],
            confidence=out["confidence"],
            aspects=out["aspects"],
            model_version=out["model_version"],
            latency_ms=latency_ms,
            source=req.source,
            product_name=req.product_name,
        )
    return out | {"latency_ms": latency_ms, "prediction_id": pred_id}


@app.post("/batch-predict")
def predict_batch(req: BatchReviewRequest):
    t0 = time.perf_counter()
    try:
        results = runtime.predict(req.texts)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}") from exc
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"count": len(results), "total_latency_ms": total_ms, "results": results}


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    if db_session_factory is None:
        raise HTTPException(status_code=503, detail="Database not initialized.")
    fb_id = log_feedback(
        db_session_factory,
        prediction_id=req.prediction_id,
        original_text=req.original_text,
        predicted_sentiment=req.predicted_sentiment,
        corrected_sentiment=req.corrected_sentiment,
        predicted_aspects=req.predicted_aspects,
        corrected_aspects=req.corrected_aspects,
        note=req.note,
    )
    return {"status": "recorded", "feedback_id": fb_id}
