"""Unit tests for Vũ Thu Trang's modules: Dashboard helpers & Evidently Drift monitor."""
from __future__ import annotations

import os
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard.app import chunk_list, compute_nmf_topic_counts, filter_by_date_range, prepare_batch_texts
from src.monitor_drift import (
    _load_reference_and_current,
    build_feature_frame,
    compute_length_stats,
    compute_weekly_sentiment_trend,
)


def test_prepare_batch_texts_filters_invalid_and_clamps():
    df = pd.DataFrame({"text": ["Pin trâu", "   ", "!!!...", None, "a" * 5100]})
    idxs, texts, skipped = prepare_batch_texts(df, "text", max_chars=5000)
    assert skipped == 3
    assert idxs == [0, 4]
    assert texts[0] == "Pin trâu"
    assert len(texts[1]) == 5000


def test_chunk_list_respects_api_limit():
    items = [f"review {i}" for i in range(450)]
    chunks = chunk_list(items, chunk_size=150)
    assert [len(c) for c in chunks] == [150, 150, 150]
    assert len(chunk_list(items, chunk_size=500)[0]) == 200


def test_filter_by_date_range():
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c"],
            "created_at": ["2026-01-10T00:00:00Z", "2026-05-15T00:00:00Z", "2026-10-20T00:00:00Z"],
        }
    )
    out = filter_by_date_range(df, date(2026, 2, 1), date(2026, 9, 1))
    assert out["text"].tolist() == ["b"]


def test_compute_nmf_topic_counts():
    df = pd.DataFrame(
        {
            "text": ["Pin trâu sạc nhanh lắm", "Camera chụp ảnh đẹp nét", "Máy bị lỗi đơ"],
            "sentiment": ["tích cực", "tích cực", "tiêu cực"],
        }
    )
    topics = [["camera", "chụp", "ảnh"], ["lỗi", "đơ"], ["pin", "sạc"]]
    res = compute_nmf_topic_counts(df, topics)
    assert len(res) == 3
    assert res["Tổng khớp"].tolist() == [1, 1, 1]


def test_monitor_drift_helpers_and_fallback(tmp_path):
    cur_csv = tmp_path / "predictions.csv"
    df = pd.DataFrame(
        {
            "text": [
                "Pin rất tốt và bền",
                "Giao hàng nhanh đóng gói đẹp",
                "Camera mờ quá không thích",
                "Sản phẩm tạm ổn trong tầm giá",
                "Nhân viên tư vấn rất nhiệt tình",
                "Máy nóng và hay bị lag khi chơi game",
            ],
            "sentiment": ["tích cực", "tích cực", "tiêu cực", "trung tính", "tích cực", "tiêu cực"],
            "created_at": [
                "2026-01-05T10:00:00Z",
                "2026-01-12T10:00:00Z",
                "2026-02-02T10:00:00Z",
                "2026-02-09T10:00:00Z",
                "2026-03-01T10:00:00Z",
                "2026-03-08T10:00:00Z",
            ],
        }
    )
    df.to_csv(cur_csv, index=False)

    ref_raw, cur_raw, ref_src = _load_reference_and_current(str(tmp_path / "missing_train.csv"), str(cur_csv))
    assert ref_src == "temporal_split_from_predictions"
    assert len(ref_raw) == 3 and len(cur_raw) == 3

    ref_feat = build_feature_frame(ref_raw)
    cur_feat = build_feature_frame(cur_raw)
    assert set(ref_feat.columns) == {"word_count", "char_count", "sentiment"}

    len_stats = compute_length_stats(ref_feat, cur_feat)
    assert "word_count" in len_stats and "char_count" in len_stats

    weekly = compute_weekly_sentiment_trend(df)
    assert len(weekly) >= 3
    assert all("ratio_tích cực" in row for row in weekly)

