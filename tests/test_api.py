"""Automated API smoke & robustness tests using FastAPI TestClient."""
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import api.main as api_mod
from src.db import init_db


class _DummyEstimator:
    def __init__(self, prob: float = 0.7):
        self._p = prob

    def predict_proba(self, X):
        n = X.shape[0]
        return np.tile([1.0 - self._p, self._p], (n, 1))


class _DummySent:
    def predict_proba(self, X):
        n = X.shape[0]
        return np.tile([0.1, 0.15, 0.75], (n, 1))


class _DummyVec:
    def transform(self, texts):
        return np.zeros((len(texts), 5))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Use isolated SQLite DB per test & load real model if present, else dummy mock
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    api_mod.db_session_factory = init_db(db_url)

    if api_mod.ModelRuntime.has_valid_onnx("models/visobert_onnx"):
        api_mod.runtime._load_onnx("models/visobert_onnx")
    elif os.path.exists("models/xgb.pkl"):
        api_mod.runtime._load_xgboost("models/xgb.pkl")
    else:
        api_mod.runtime.backend = "xgboost"
        api_mod.runtime.model_version = "dummy-test-v1"
        api_mod.runtime.aspects = ["BATTERY", "CAMERA"]
        api_mod.runtime.sent_labels = ["tiêu cực", "trung tính", "tích cực"]
        api_mod.runtime.topic_thresholds = np.array([0.5, 0.5], dtype=np.float32)
        api_mod.runtime.preprocess_mode = "seg"
        api_mod.runtime._vec = _DummyVec()
        api_mod.runtime._sent_clf = _DummySent()
        api_mod.runtime._topic_clfs = [_DummyEstimator(0.8), _DummyEstimator(0.2)]

    with TestClient(api_mod.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["num_aspects"] >= 2


def test_predict_valid_and_logged(client):
    r = client.post("/predict", json={"text": "Máy đẹp, pin trâu nhưng giao hàng hơi chậm", "source": "tiki"})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] in ("tiêu cực", "trung tính", "tích cực")
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["aspects"], list)
    assert body["latency_ms"] >= 0.0
    assert body["prediction_id"] is not None

    stats = client.get("/stats").json()
    assert stats["total_predictions"] >= 1


def test_predict_rejects_empty_whitespace_and_punctuation_only(client):
    for bad in ("", "    ", "!!!???...", "https://only-url.vn"):
        r = client.post("/predict", json={"text": bad})
        assert r.status_code == 422, f"Expected 422 for {bad!r}, got {r.status_code}"


def test_batch_predict_valid_and_per_item_limits(client):
    r = client.post("/batch-predict", json={"texts": ["Pin rất trâu", "Màn hình hơi tối"]})
    assert r.status_code == 200
    assert r.json()["count"] == 2

    # Per-item length limit must reject oversized string inside batch (DoS protection)
    r_big = client.post("/batch-predict", json={"texts": ["a" * 5001]})
    assert r_big.status_code == 422

    # Empty string inside batch must be rejected
    r_empty = client.post("/batch-predict", json={"texts": ["Pin tốt", "   "]})
    assert r_empty.status_code == 422


def test_feedback_endpoint(client):
    r = client.post(
        "/feedback",
        json={
            "original_text": "Máy tạm ổn",
            "predicted_sentiment": "tích cực",
            "corrected_sentiment": "trung tính",
            "predicted_aspects": ["GENERAL"],
            "corrected_aspects": ["GENERAL"],
            "note": "Khách đánh giá trung lập",
        },
    )
    assert r.status_code == 200
    assert r.json()["status"] == "recorded"
