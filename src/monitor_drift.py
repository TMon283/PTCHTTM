"""Evidently Data Drift monitoring scaffold.

TODO (Vũ Thu Trang - Thành viên phụ trách Giám sát & Kiểm thử):
  - Bổ sung biểu đồ drift độ dài câu, tỉ lệ cảm xúc dự đoán theo tuần và ngưỡng cảnh báo tự động
  - Tích hợp lịch chạy tuần với GitHub Actions để kích hoạt retrain khi drift vượt ngưỡng
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_feature_frame(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    texts = df[text_col].fillna("").astype(str)
    return pd.DataFrame(
        {
            "word_count": texts.str.split().str.len().astype(float),
            "char_count": texts.str.len().astype(float),
            "sentiment": df["sentiment"].astype(str) if "sentiment" in df.columns else "unknown",
        }
    )


def run_drift_check(
    ref_csv: str = "data/processed/train.csv",
    cur_csv: str = "data/processed/predictions.csv",
    out_html: str = "results/drift_report.html",
    out_json: str = "results/drift_summary.json",
) -> dict:
    """Compare reference (train) vs current (predictions) feature distributions using Evidently."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    if not (os.path.exists(ref_csv) and os.path.exists(cur_csv)):
        raise FileNotFoundError(f"Missing reference ({ref_csv}) or current ({cur_csv}) CSV.")

    ref_raw = pd.read_csv(ref_csv)
    sent_map = {0: "tiêu cực", 1: "trung tính", 2: "tích cực"}
    if pd.api.types.is_numeric_dtype(ref_raw["sentiment"]):
        ref_raw["sentiment"] = ref_raw["sentiment"].map(sent_map).fillna("trung tính")
    cur_raw = pd.read_csv(cur_csv)

    ref_df = build_feature_frame(ref_raw, text_col="text")
    cur_df = build_feature_frame(cur_raw, text_col="text" if "text" in cur_raw.columns else "content")

    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    snapshot.save_html(out_html)

    summary = {
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "report_html": out_html,
        "status": "generated",
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    print(run_drift_check())
