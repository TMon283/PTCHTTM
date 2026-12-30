"""Evidently Data Drift monitoring & automated retrain alert module.

Author/Owner: Vũ Thu Trang (B24DTCN172) — Dashboard, Monitoring & QA.

Features:
- Compares reference dataset (`data/processed/train.csv`, with automatic temporal-split
  fallback on `data/processed/predictions.csv` when `train.csv` is not present locally)
  against current production predictions.
- Monitors text length distributions (`word_count`, `char_count`) and predicted `sentiment`
  distribution via Evidently `DataDriftPreset` + SciPy statistical tests (KS / Chi-square).
- Computes weekly predicted sentiment ratios and automated drift alert thresholds
  (`retrain_recommended`, `alert_level`) saved to `results/drift_summary.json`.
- Exports interactive HTML report (`results/drift_report.html`) for embedding in
  Streamlit Dashboard and optional summary chart (`results/drift_overview.png`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SENT_MAP = {0: "tiêu cực", 1: "trung tính", 2: "tích cực"}
SENT_ORDER = ["tiêu cực", "trung tính", "tích cực"]


def _normalize_sentiment_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.map(SENT_MAP).fillna("trung tính").astype(str)
    return series.fillna("unknown").astype(str).str.strip().str.lower()


def build_feature_frame(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Extract standardized numeric & categorical monitoring features from reviews."""
    col = text_col if text_col in df.columns else ("content" if "content" in df.columns else None)
    if col is None:
        texts = pd.Series([""] * len(df), index=df.index, dtype="object")
    else:
        texts = df[col].fillna("").astype(str)

    sentiment = (
        _normalize_sentiment_series(df["sentiment"])
        if "sentiment" in df.columns
        else pd.Series(["unknown"] * len(df), index=df.index)
    )
    return pd.DataFrame(
        {
            "word_count": texts.str.split().str.len().astype(float),
            "char_count": texts.str.len().astype(float),
            "sentiment": sentiment,
        }
    )


def compute_weekly_sentiment_trend(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute weekly review counts and sentiment ratios (%) for monitoring."""
    if df.empty or "created_at" not in df.columns or "sentiment" not in df.columns:
        return []
    tmp = df.copy()
    tmp["created_at"] = pd.to_datetime(tmp["created_at"], errors="coerce", utc=True)
    tmp = tmp.dropna(subset=["created_at"])
    if tmp.empty:
        return []
    tmp["sentiment"] = _normalize_sentiment_series(tmp["sentiment"])
    tmp["week"] = tmp["created_at"].dt.tz_localize(None).dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")

    grouped = tmp.groupby(["week", "sentiment"]).size().unstack(fill_value=0)
    rows: list[dict[str, Any]] = []
    for week, counts in grouped.iterrows():
        total = int(counts.sum())
        if total <= 0:
            continue
        row: dict[str, Any] = {"week": str(week), "total": total}
        for label in SENT_ORDER:
            cnt = int(counts.get(label, 0))
            row[f"count_{label}"] = cnt
            row[f"ratio_{label}"] = round(cnt / total, 4)
        rows.append(row)
    return sorted(rows, key=lambda r: r["week"])


def compute_length_stats(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize reference vs current text length distributions (word & char counts)."""
    stats: dict[str, Any] = {}
    for col in ("word_count", "char_count"):
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ref_mean = float(np.mean(ref_vals)) if len(ref_vals) else 0.0
        cur_mean = float(np.mean(cur_vals)) if len(cur_vals) else 0.0
        rel_shift = ((cur_mean - ref_mean) / ref_mean) if ref_mean > 0 else 0.0
        stats[col] = {
            "ref_mean": round(ref_mean, 2),
            "ref_median": round(float(np.median(ref_vals)), 2) if len(ref_vals) else 0.0,
            "ref_p95": round(float(np.percentile(ref_vals, 95)), 2) if len(ref_vals) else 0.0,
            "cur_mean": round(cur_mean, 2),
            "cur_median": round(float(np.median(cur_vals)), 2) if len(cur_vals) else 0.0,
            "cur_p95": round(float(np.percentile(cur_vals, 95)), 2) if len(cur_vals) else 0.0,
            "mean_shift_pct": round(rel_shift * 100.0, 2),
        }
    return stats


def _compute_statistical_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Run SciPy KS test (numeric) and Chi-square test (categorical) per monitored column."""
    from scipy.stats import chi2_contingency, ks_2samp

    results: dict[str, dict[str, Any]] = {}
    for col in ("word_count", "char_count"):
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
        if len(ref_vals) >= 2 and len(cur_vals) >= 2:
            stat, pval = ks_2samp(ref_vals, cur_vals)
            results[col] = {
                "test": "ks_2samp",
                "statistic": round(float(stat), 4),
                "p_value": round(float(pval), 6),
                "drifted": bool(pval < p_value_threshold),
            }
        else:
            results[col] = {"test": "ks_2samp", "statistic": 0.0, "p_value": 1.0, "drifted": False}

    # Sentiment categorical drift
    all_cats = sorted(set(ref_df["sentiment"].unique()).union(set(cur_df["sentiment"].unique())))
    ref_counts = [int((ref_df["sentiment"] == c).sum()) for c in all_cats]
    cur_counts = [int((cur_df["sentiment"] == c).sum()) for c in all_cats]
    table = np.array([ref_counts, cur_counts], dtype=float)
    valid_cols = table.sum(axis=0) > 0
    table = table[:, valid_cols]
    if table.shape[1] >= 2 and table.sum() > 0:
        chi2, pval, _, _ = chi2_contingency(table)
        results["sentiment"] = {
            "test": "chi2_contingency",
            "statistic": round(float(chi2), 4),
            "p_value": round(float(pval), 6),
            "drifted": bool(pval < p_value_threshold),
        }
    else:
        results["sentiment"] = {"test": "chi2_contingency", "statistic": 0.0, "p_value": 1.0, "drifted": False}
    return results


def _sentiment_distribution(df: pd.DataFrame) -> dict[str, float]:
    total = len(df)
    if total == 0:
        return {label: 0.0 for label in SENT_ORDER}
    vc = df["sentiment"].value_counts()
    return {label: round(float(vc.get(label, 0)) / total, 4) for label in SENT_ORDER}


def _extract_evidently_drift_share(snapshot_dict: dict[str, Any]) -> tuple[float | None, list[str]]:
    """Defensively parse drifted share and column names from Evidently 0.7+ snapshot dict."""
    drift_share: float | None = None
    drifted_cols: list[str] = []
    metrics = snapshot_dict.get("metrics", [])
    if not isinstance(metrics, list):
        return None, []
    for item in metrics:
        if not isinstance(item, dict):
            continue
        metric_id = str(item.get("metric_id", ""))
        val = item.get("value")
        if "DriftedColumnsCount" in metric_id and isinstance(val, dict):
            share = val.get("share")
            if share is not None:
                drift_share = float(share)
        elif "ValueDrift" in metric_id:
            config = item.get("config", {})
            col_name = config.get("column")
            threshold = config.get("threshold", 0.05)
            if col_name and isinstance(val, (int, float)):
                # For p-value based ValueDrift, val < threshold means drifted
                if float(val) < float(threshold):
                    drifted_cols.append(str(col_name))
    return drift_share, drifted_cols


def _save_drift_overview_chart(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    weekly_trend: list[dict[str, Any]],
    out_png: str,
) -> str | None:
    """Save a 2-panel drift chart (word count distribution + weekly sentiment ratio)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)

    # Panel 1: Word count distribution
    ax1 = axes[0]
    cap = max(
        float(np.percentile(ref_df["word_count"], 98)) if len(ref_df) else 50.0,
        float(np.percentile(cur_df["word_count"], 98)) if len(cur_df) else 50.0,
        10.0,
    )
    bins = np.linspace(0, cap, 25)
    ax1.hist(ref_df["word_count"].clip(upper=cap), bins=bins, density=True, alpha=0.55, label="Reference", color="#1f77b4")
    ax1.hist(cur_df["word_count"].clip(upper=cap), bins=bins, density=True, alpha=0.55, label="Current", color="#ff7f0e")
    ax1.set_title("Phân bố độ dài câu (số từ): Reference vs Current")
    ax1.set_xlabel("Số từ mỗi đánh giá")
    ax1.set_ylabel("Mật độ")
    ax1.legend()
    ax1.grid(alpha=0.25)

    # Panel 2: Weekly sentiment ratio
    ax2 = axes[1]
    if weekly_trend:
        weeks = [r["week"] for r in weekly_trend]
        x = np.arange(len(weeks))
        colors = {"tích cực": "#2ca02c", "trung tính": "#ffbf00", "tiêu cực": "#d62728"}
        for label in SENT_ORDER:
            ys = [r.get(f"ratio_{label}", 0.0) * 100.0 for r in weekly_trend]
            ax2.plot(x, ys, marker="o", linewidth=1.8, label=label.capitalize(), color=colors[label])
        step = max(1, len(weeks) // 6)
        ax2.set_xticks(x[::step])
        ax2.set_xticklabels(weeks[::step], rotation=30, ha="right", fontsize=8)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("Tỉ lệ (%)")
        ax2.set_title("Xu hướng tỉ lệ cảm xúc dự đoán theo tuần")
        ax2.legend()
        ax2.grid(alpha=0.25)
    else:
        # Fallback: bar comparison of sentiment distribution
        ref_dist = _sentiment_distribution(ref_df)
        cur_dist = _sentiment_distribution(cur_df)
        x = np.arange(len(SENT_ORDER))
        w = 0.35
        ax2.bar(x - w / 2, [ref_dist[s] * 100 for s in SENT_ORDER], width=w, label="Reference", color="#1f77b4")
        ax2.bar(x + w / 2, [cur_dist[s] * 100 for s in SENT_ORDER], width=w, label="Current", color="#ff7f0e")
        ax2.set_xticks(x)
        ax2.set_xticklabels([s.capitalize() for s in SENT_ORDER])
        ax2.set_ylabel("Tỉ lệ (%)")
        ax2.set_title("So sánh phân bố cảm xúc: Reference vs Current")
        ax2.legend()
        ax2.grid(alpha=0.25, axis="y")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _load_reference_and_current(
    ref_csv: str,
    cur_csv: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load reference & current DataFrames, with safe temporal-split fallback if ref_csv is absent."""
    if not os.path.exists(cur_csv):
        raise FileNotFoundError(f"Missing current predictions CSV: {cur_csv}")

    cur_raw = pd.read_csv(cur_csv)
    if os.path.exists(ref_csv):
        ref_raw = pd.read_csv(ref_csv)
        return ref_raw, cur_raw, f"file:{ref_csv}"

    # Fallback when data/processed/train.csv is not present in the local checkout:
    # split predictions chronologically (older 50% as reference, newer 50% as current)
    if len(cur_raw) < 4:
        raise FileNotFoundError(
            f"Missing reference ({ref_csv}) and current ({cur_csv}) has too few rows ({len(cur_raw)}) to split."
        )
    ordered = cur_raw.copy()
    if "created_at" in ordered.columns:
        ordered["_dt"] = pd.to_datetime(ordered["created_at"], errors="coerce", utc=True)
        ordered = ordered.sort_values("_dt", na_position="first").drop(columns=["_dt"]).reset_index(drop=True)
    mid = len(ordered) // 2
    return ordered.iloc[:mid].copy(), ordered.iloc[mid:].copy(), "temporal_split_from_predictions"


def run_drift_check(
    ref_csv: str = "data/processed/train.csv",
    cur_csv: str = "data/processed/predictions.csv",
    out_html: str = "results/drift_report.html",
    out_json: str = "results/drift_summary.json",
    out_png: str = "results/drift_overview.png",
    alert_threshold: float = 0.3,
    sentiment_shift_threshold: float = 0.10,
) -> dict[str, Any]:
    """Compare reference vs current feature distributions using Evidently + automated alerts."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    ref_raw, cur_raw, ref_source = _load_reference_and_current(ref_csv, cur_csv)
    ref_df = build_feature_frame(ref_raw, text_col="text")
    cur_df = build_feature_frame(cur_raw, text_col="text" if "text" in cur_raw.columns else "content")

    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=cur_df)
    snapshot.save_html(out_html)

    # Statistical drift + Evidently summary extraction
    stat_drift = _compute_statistical_drift(ref_df, cur_df)
    ev_share, ev_cols = _extract_evidently_drift_share(snapshot.dict() if hasattr(snapshot, "dict") else {})
    stat_drifted_cols = [col for col, info in stat_drift.items() if info["drifted"]]
    stat_share = len(stat_drifted_cols) / max(len(stat_drift), 1)

    drift_share = round(ev_share if ev_share is not None else stat_share, 4)
    drifted_columns = sorted(set(ev_cols or stat_drifted_cols))

    ref_sent_dist = _sentiment_distribution(ref_df)
    cur_sent_dist = _sentiment_distribution(cur_df)
    max_sent_shift = round(
        max(abs(cur_sent_dist[s] - ref_sent_dist[s]) for s in SENT_ORDER),
        4,
    )

    retrain_recommended = bool(drift_share >= alert_threshold or max_sent_shift >= sentiment_shift_threshold)
    if drift_share >= max(alert_threshold, 0.5) or max_sent_shift >= sentiment_shift_threshold * 1.5:
        alert_level = "critical"
        alert_message = (
            f"Cảnh báo MỨC CAO: Phát hiện drift trên {len(drifted_columns)}/{len(stat_drift)} đặc trưng "
            f"(tỉ lệ {drift_share:.0%}, lệch phân bố cảm xúc tối đa {max_sent_shift:.1%}). "
            "Khuyến nghị kích hoạt tái huấn luyện (retrain) mô hình."
        )
    elif retrain_recommended:
        alert_level = "warning"
        alert_message = (
            f"Cảnh báo MỨC TRUNG BÌNH: Drift vượt ngưỡng cài đặt (tỉ lệ {drift_share:.0%}, "
            f"lệch cảm xúc tối đa {max_sent_shift:.1%}). Nên kiểm tra dữ liệu mới và cân nhắc retrain."
        )
    else:
        alert_level = "ok"
        alert_message = (
            f"Ổn định: Tỉ lệ drift {drift_share:.0%} (< ngưỡng {alert_threshold:.0%}), "
            f"lệch phân bố cảm xúc tối đa {max_sent_shift:.1%}. Chưa cần tái huấn luyện."
        )

    # Weekly trend on full current predictions CSV
    full_cur = pd.read_csv(cur_csv)
    weekly_trend = compute_weekly_sentiment_trend(full_cur)
    length_stats = compute_length_stats(ref_df, cur_df)
    chart_path = _save_drift_overview_chart(ref_df, cur_df, weekly_trend, out_png)

    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "generated",
        "reference_source": ref_source,
        "current_source": cur_csv,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "drift_share": drift_share,
        "drifted_columns": drifted_columns,
        "alert_threshold": float(alert_threshold),
        "sentiment_shift_threshold": float(sentiment_shift_threshold),
        "max_sentiment_shift": max_sent_shift,
        "retrain_recommended": retrain_recommended,
        "alert_level": alert_level,
        "alert_message": alert_message,
        "column_drift": stat_drift,
        "length_stats": length_stats,
        "sentiment_distribution": {
            "reference": ref_sent_dist,
            "current": cur_sent_dist,
        },
        "weekly_sentiment_trend": weekly_trend,
        "report_html": out_html,
        "overview_chart": chart_path,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Evidently Data Drift monitoring & retrain alert check.")
    parser.add_argument("--ref-csv", default="data/processed/train.csv", help="Reference CSV path")
    parser.add_argument("--cur-csv", default="data/processed/predictions.csv", help="Current predictions CSV path")
    parser.add_argument("--out-html", default="results/drift_report.html", help="Output Evidently HTML path")
    parser.add_argument("--out-json", default="results/drift_summary.json", help="Output JSON summary path")
    parser.add_argument("--out-png", default="results/drift_overview.png", help="Output overview chart PNG path")
    parser.add_argument("--alert-threshold", type=float, default=0.3, help="Drift share threshold for retrain alert")
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when retrain_recommended is True (for CI/CD automation)",
    )
    args = parser.parse_args()

    summary = run_drift_check(
        ref_csv=args.ref_csv,
        cur_csv=args.cur_csv,
        out_html=args.out_html,
        out_json=args.out_json,
        out_png=args.out_png,
        alert_threshold=args.alert_threshold,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "weekly_sentiment_trend"}, ensure_ascii=False, indent=2))
    if args.fail_on_drift and summary["retrain_recommended"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
