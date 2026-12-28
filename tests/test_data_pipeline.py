"""Tests for crawler schema normalization, idempotent deduplication, and labeling logic."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crawler.base import save_jsonl
from src.prepare_data import derive_sentiment_from_aspects


def test_crawler_idempotent_deduplication(tmp_path):
    out = tmp_path / "tiki.jsonl"
    batch1 = [
        {"review_id": "1", "source": "tiki", "product_id": "p1", "content": "Pin trâu dùng rất tốt", "rating": 5},
        {"review_id": "2", "source": "tiki", "product_id": "p1", "content": "   ", "rating": 5},  # empty -> skipped
    ]
    res1 = save_jsonl(batch1, str(out))
    assert res1["total"] == 1 and res1["added"] == 1

    # Re-running with same review_id or duplicate text must NOT duplicate rows
    batch2 = [
        {"review_id": "1", "source": "tiki", "product_id": "p1", "content": "Pin trâu dùng rất tốt", "rating": 5},
        {"review_id": "3", "source": "tiki", "product_id": "p1", "content": "Camera nét lắm", "rating": 5},
    ]
    res2 = save_jsonl(batch2, str(out))
    assert res2["total"] == 2 and res2["added"] == 1


def test_derive_sentiment_from_aspects():
    assert derive_sentiment_from_aspects([("BATTERY", "positive"), ("CAMERA", "neutral")]) == 2
    assert derive_sentiment_from_aspects([("BATTERY", "negative"), ("CAMERA", "neutral")]) == 0
    assert derive_sentiment_from_aspects([("BATTERY", "positive"), ("CAMERA", "negative")]) == 1
