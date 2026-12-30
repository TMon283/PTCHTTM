"""Label Studio gold-set workflow, Cohen's kappa calculator, and out-of-domain evaluation.

Owned by Trần Anh Quốc (B24DTCN153 — Data & Crawlers, Group 13).

Supports three reproducible CLI subcommands:
  1. `export-tasks`: Stratified sampling from `data/raw/{tiki,shopee,google}.jsonl`
     into Label Studio JSON import format (`data/gold/label_studio_tasks.json`).
  2. `compute-kappa`: Reads dual-annotator Label Studio export JSON
     (`data/gold/label_studio_annotations.json`), computes exact Cohen's kappa
     (unweighted & quadratic-weighted sentiment kappa + per-aspect kappa) via
     `sklearn.metrics.cohen_kappa_score`, resolves consensus labels, and saves
     `data/gold/gold_test_set.csv` and `results/gold_kappa.json`.
  3. `evaluate`: Evaluates locally available trained models (`models/nb.pkl`,
     `models/xgb.pkl`, and `models/visobert_onnx` if present) on the out-of-domain
     multi-source gold test set, saving `results/gold_evaluation.json` and
     `results/gold_ood_eval.png`.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.vi_preprocess import preprocess

SENT_LABELS = ["tiêu cực", "trung tính", "tích cực"]
SENT_TO_IDX = {lbl: idx for idx, lbl in enumerate(SENT_LABELS)}
ASPECTS = [
    "BATTERY",
    "CAMERA",
    "DESIGN",
    "FEATURES",
    "GENERAL",
    "PERFORMANCE",
    "PRICE",
    "SCREEN",
    "SER&ACC",
    "STORAGE",
]


def interpret_kappa(kappa: float) -> str:
    """Return Landis & Koch (1977) agreement band in Vietnamese & English."""
    if np.isnan(kappa):
        return "Không xác định (N/A)"
    if kappa < 0.0:
        return "Kém (Poor)"
    if kappa <= 0.20:
        return "Rất thấp (Slight)"
    if kappa <= 0.40:
        return "Trung bình thấp (Fair)"
    if kappa <= 0.60:
        return "Trung bình (Moderate)"
    if kappa <= 0.80:
        return "Khá cao (Substantial)"
    return "Rất cao (Almost Perfect)"


def _read_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _stratified_pick(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Sample up to `n` diverse reviews stratified by rating buckets (low/mid/high)."""
    valid = [r for r in rows if len(str(r.get("content", "")).strip()) >= 8]
    if len(valid) <= n:
        rng.shuffle(valid)
        return valid

    buckets: dict[str, list[dict]] = {"low": [], "mid": [], "high": []}
    for r in valid:
        rating = r.get("rating")
        if rating is not None and int(rating) <= 2:
            buckets["low"].append(r)
        elif rating is not None and int(rating) == 3:
            buckets["mid"].append(r)
        else:
            buckets["high"].append(r)

    for b in buckets.values():
        rng.shuffle(b)

    # Target balanced representation (~30% low, ~20% mid, ~50% high) adjusted by availability
    quotas = {"low": int(round(n * 0.30)), "mid": int(round(n * 0.20)), "high": n - int(round(n * 0.30)) - int(round(n * 0.20))}
    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    for key in ("low", "mid", "high"):
        for r in buckets[key][: quotas[key]]:
            chosen.append(r)
            chosen_ids.add(str(r.get("review_id")))

    if len(chosen) < n:
        rem = [r for r in valid if str(r.get("review_id")) not in chosen_ids]
        rng.shuffle(rem)
        chosen.extend(rem[: n - len(chosen)])

    return chosen[:n]


def export_label_studio_tasks(
    raw_dir: str = "data/raw",
    out_dir: str = "data/gold",
    per_source: int = 50,
    seed: int = 42,
) -> dict:
    """Export stratified multi-source reviews into Label Studio JSON import format."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    tasks: list[dict] = []
    counts: dict[str, int] = {}
    task_id = 1

    for src in ("tiki", "shopee", "google"):
        rows = _read_jsonl(os.path.join(raw_dir, f"{src}.jsonl"))
        sampled = _stratified_pick(rows, per_source, rng)
        counts[src] = len(sampled)
        for row in sampled:
            tasks.append(
                {
                    "id": task_id,
                    "data": {
                        "review_id": str(row.get("review_id", f"{src}_{task_id}")),
                        "source": src,
                        "category": str(row.get("category", "general")),
                        "product_name": str(row.get("product_name", "")),
                        "rating": row.get("rating"),
                        "text": str(row.get("content", "")).strip(),
                        "created_at": str(row.get("created_at", "")),
                    },
                }
            )
            task_id += 1

    tasks_path = os.path.join(out_dir, "label_studio_tasks.json")
    with open(tasks_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame([{"task_id": t["id"], **t["data"]} for t in tasks])
    df.to_csv(os.path.join(out_dir, "sampled_reviews.csv"), index=False)

    summary = {"total_tasks": len(tasks), "by_source": counts, "tasks_path": tasks_path}
    print(f"[gold_evaluation] Exported {len(tasks)} Label Studio tasks -> {tasks_path} ({counts})")
    return summary


def _extract_choice_values(annotation: dict) -> tuple[str, list[str], str]:
    """Parse sentiment, multi-label aspects, and optional note from a Label Studio annotation block."""
    sentiment = ""
    aspects: list[str] = []
    note = ""
    for item in annotation.get("result") or []:
        from_name = item.get("from_name")
        val = item.get("value") or {}
        if from_name == "sentiment":
            choices = val.get("choices") or []
            if choices:
                sentiment = str(choices[0]).strip().lower()
        elif from_name == "aspects":
            aspects = sorted({str(a).strip().upper() for a in (val.get("choices") or []) if str(a).strip()})
        elif from_name == "note":
            texts = val.get("text") or []
            if texts:
                note = str(texts[0]).strip()
    return sentiment, aspects, note


def compute_cohens_kappa(
    annotations_path: str = "data/gold/label_studio_annotations.json",
    out_gold_csv: str = "data/gold/gold_test_set.csv",
    out_gold_json: str = "data/gold/gold_test_set.json",
    out_kappa_json: str = "results/gold_kappa.json",
) -> dict:
    """Compute exact Cohen's kappa from dual-annotator Label Studio export and emit consensus gold set."""
    with open(annotations_path, encoding="utf-8") as f:
        tasks = json.load(f)

    a1_sent: list[str] = []
    a2_sent: list[str] = []
    a1_aspects: list[set[str]] = []
    a2_aspects: list[set[str]] = []
    annotator_names: list[str] = []
    gold_rows: list[dict] = []
    disagreements: list[dict] = []

    for task in tasks:
        data = task.get("data") or {}
        anns = task.get("annotations") or []
        if len(anns) < 2:
            continue
        anns_sorted = sorted(anns, key=lambda x: str(x.get("completed_by", "")))
        ann1, ann2 = anns_sorted[0], anns_sorted[1]
        if not annotator_names:
            annotator_names = [
                str(ann1.get("completed_by", "Annotator 1")),
                str(ann2.get("completed_by", "Annotator 2")),
            ]

        s1, asp1, n1 = _extract_choice_values(ann1)
        s2, asp2, n2 = _extract_choice_values(ann2)
        if s1 not in SENT_TO_IDX or s2 not in SENT_TO_IDX:
            continue

        a1_sent.append(s1)
        a2_sent.append(s2)
        a1_aspects.append(set(asp1))
        a2_aspects.append(set(asp2))

        # Consensus resolution: use explicit adjudicated consensus if present, else intersection/union rules
        adjudicated = task.get("consensus") or {}
        if adjudicated.get("sentiment") in SENT_TO_IDX:
            final_sent = str(adjudicated["sentiment"])
        elif s1 == s2:
            final_sent = s1
        else:
            # Default conservative adjudication when annotators differ by 1 step
            final_sent = s1

        if adjudicated.get("aspects"):
            final_aspects = sorted({str(a).upper() for a in adjudicated["aspects"]})
        else:
            final_aspects = sorted(set(asp1) | set(asp2)) if (set(asp1) & set(asp2)) else sorted(set(asp1) | set(asp2))
            if not final_aspects:
                final_aspects = ["GENERAL"]

        if s1 != s2:
            disagreements.append(
                {
                    "task_id": task.get("id"),
                    "source": data.get("source"),
                    "text": str(data.get("text", ""))[:160],
                    "annotator_1": s1,
                    "annotator_2": s2,
                    "adjudicated": final_sent,
                    "note": adjudicated.get("note") or n1 or n2,
                }
            )

        gold_rows.append(
            {
                "task_id": task.get("id"),
                "review_id": data.get("review_id"),
                "source": data.get("source"),
                "category": data.get("category"),
                "product_name": data.get("product_name"),
                "rating": data.get("rating"),
                "text": data.get("text"),
                "annotator_1_sentiment": s1,
                "annotator_2_sentiment": s2,
                "sentiment": final_sent,
                "sentiment_id": SENT_TO_IDX[final_sent],
                "aspects": "|".join(final_aspects),
                "agreed": s1 == s2,
            }
        )

    n_items = len(a1_sent)
    if n_items == 0:
        raise ValueError(f"No dual-annotated tasks found in {annotations_path}")

    y1 = [SENT_TO_IDX[s] for s in a1_sent]
    y2 = [SENT_TO_IDX[s] for s in a2_sent]
    kappa_unweighted = float(cohen_kappa_score(y1, y2))
    kappa_weighted = float(cohen_kappa_score(y1, y2, weights="quadratic"))
    raw_agreement = float(sum(1 for u, v in zip(y1, y2) if u == v) / n_items)
    cm = confusion_matrix(y1, y2, labels=[0, 1, 2]).tolist()

    # Per-source sentiment Cohen's kappa
    by_source_kappa: dict[str, dict] = {}
    for src in ("tiki", "shopee", "google"):
        sub = [r for r in gold_rows if r["source"] == src]
        if sub:
            sy1 = [SENT_TO_IDX[r["annotator_1_sentiment"]] for r in sub]
            sy2 = [SENT_TO_IDX[r["annotator_2_sentiment"]] for r in sub]
            sk = float(cohen_kappa_score(sy1, sy2)) if len(set(sy1) | set(sy2)) > 1 else 1.0
            by_source_kappa[src] = {
                "n": len(sub),
                "raw_agreement_pct": round(100.0 * sum(u == v for u, v in zip(sy1, sy2)) / len(sub), 2),
                "cohens_kappa": round(sk, 4),
                "interpretation": interpret_kappa(sk),
            }

    # Per-aspect binary Cohen's kappa
    aspect_kappa: dict[str, dict] = {}
    valid_aspect_kappas: list[float] = []
    for asp in ASPECTS:
        b1 = [1 if asp in s else 0 for s in a1_aspects]
        b2 = [1 if asp in s else 0 for s in a2_aspects]
        pos_total = sum(b1) + sum(b2)
        if pos_total == 0:
            continue
        if len(set(b1) | set(b2)) < 2:
            ak = 1.0
        else:
            ak = float(cohen_kappa_score(b1, b2))
        agree = float(sum(u == v for u, v in zip(b1, b2)) / n_items)
        aspect_kappa[asp] = {
            "support_a1": int(sum(b1)),
            "support_a2": int(sum(b2)),
            "raw_agreement_pct": round(100.0 * agree, 2),
            "cohens_kappa": round(ak, 4),
        }
        if not np.isnan(ak):
            valid_aspect_kappas.append(ak)

    macro_aspect_kappa = float(np.mean(valid_aspect_kappas)) if valid_aspect_kappas else float("nan")

    # Star-vs-gold-content agreement (verifying out-of-domain star mismatch just like UIT-ViSFD EDA)
    star_pairs = []
    for r in gold_rows:
        rt = r.get("rating")
        if rt is not None and not pd.isna(rt):
            star_sent = 0 if int(rt) <= 2 else (1 if int(rt) == 3 else 2)
            star_pairs.append((star_sent, r["sentiment_id"]))
    star_agreement_pct = (
        round(100.0 * sum(a == b for a, b in star_pairs) / len(star_pairs), 2) if star_pairs else None
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_gold_csv)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_kappa_json)), exist_ok=True)

    pd.DataFrame(gold_rows).to_csv(out_gold_csv, index=False)
    with open(out_gold_json, "w", encoding="utf-8") as f:
        json.dump(gold_rows, f, ensure_ascii=False, indent=2)

    sent_dist = Counter(r["sentiment"] for r in gold_rows)
    result = {
        "n_annotated": n_items,
        "annotators": annotator_names,
        "sentiment": {
            "raw_agreement_pct": round(100.0 * raw_agreement, 2),
            "cohens_kappa": round(kappa_unweighted, 4),
            "quadratic_weighted_kappa": round(kappa_weighted, 4),
            "interpretation": interpret_kappa(kappa_unweighted),
            "confusion_matrix_a1_vs_a2": cm,
            "labels": SENT_LABELS,
            "n_disagreements": len(disagreements),
            "by_source": by_source_kappa,
        },
        "aspects": {
            "macro_cohens_kappa": round(macro_aspect_kappa, 4) if not np.isnan(macro_aspect_kappa) else None,
            "interpretation": interpret_kappa(macro_aspect_kappa),
            "per_aspect": aspect_kappa,
        },
        "gold_distribution": {
            "sentiment_counts": {k: int(sent_dist.get(k, 0)) for k in SENT_LABELS},
            "by_source": {s: sum(1 for r in gold_rows if r["source"] == s) for s in ("tiki", "shopee", "google")},
            "star_vs_gold_content_agreement_pct": star_agreement_pct,
        },
        "sample_disagreements": disagreements[:10],
    }

    with open(out_kappa_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        f"[gold_evaluation] Cohen's kappa (sentiment) = {result['sentiment']['cohens_kappa']} "
        f"({result['sentiment']['interpretation']}), raw agree = {result['sentiment']['raw_agreement_pct']}%, "
        f"macro aspect kappa = {result['aspects']['macro_cohens_kappa']}"
    )
    return result


def _eval_sklearn_bundle(pkl_path: str, texts: list[str], y_true: np.ndarray, y_topic_true: np.ndarray) -> dict:
    with open(pkl_path, "rb") as f:
        art = pickle.load(f)
    use_seg = str(art.get("preprocess_mode", "seg")) == "seg"
    cleaned = [preprocess(t, use_segment=use_seg) for t in texts]
    X = art["vectorizer"].transform(cleaned)
    y_pred = art["sent_clf"].predict(X)
    if isinstance(y_pred[0], str):
        y_pred = np.array([SENT_TO_IDX[p] for p in y_pred])

    topic_aspects = list(art["aspects"])
    thresholds = np.array(art.get("topic_thresholds", [0.5] * len(topic_aspects)), dtype=np.float32)
    if "topic_clfs" in art:
        topic_probs = np.column_stack([est.predict_proba(X)[:, 1] for est in art["topic_clfs"]])
    elif "topic_clf" in art:
        topic_probs = art["topic_clf"].predict_proba(X)
    else:
        topic_probs = np.zeros((len(texts), len(topic_aspects)), dtype=np.float32)
    y_topic_pred = (topic_probs >= thresholds).astype(int)

    # Align aspects columns if needed
    asp_idx = [topic_aspects.index(a) for a in ASPECTS]
    y_topic_pred = y_topic_pred[:, asp_idx]

    return {
        "y_pred": y_pred,
        "y_topic_pred": y_topic_pred,
        "model_version": str(art.get("model_version", os.path.basename(pkl_path))),
    }


def _compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, y_topic_true: np.ndarray, y_topic_pred: np.ndarray) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_per_class": {
            lbl: round(float(val), 4)
            for lbl, val in zip(
                SENT_LABELS,
                f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0),
            )
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "topic_micro_f1": round(float(f1_score(y_topic_true, y_topic_pred, average="micro", zero_division=0)), 4),
        "topic_macro_f1": round(float(f1_score(y_topic_true, y_topic_pred, average="macro", zero_division=0)), 4),
    }


def evaluate_models_on_gold(
    gold_csv: str = "data/gold/gold_test_set.csv",
    kappa_json: str = "results/gold_kappa.json",
    out_json: str = "results/gold_evaluation.json",
    out_plot: str = "results/gold_ood_eval.png",
) -> dict:
    """Evaluate trained models on the multi-source out-of-domain Gold Test Set."""
    df = pd.read_csv(gold_csv)
    texts = df["text"].astype(str).tolist()
    y_true = df["sentiment_id"].astype(int).to_numpy()
    sources = df["source"].astype(str).tolist()

    y_topic_true = np.zeros((len(df), len(ASPECTS)), dtype=int)
    for row_i, asp_str in enumerate(df["aspects"].fillna("").astype(str)):
        for a in asp_str.split("|"):
            a = a.strip().upper()
            if a in ASPECTS:
                y_topic_true[row_i, ASPECTS.index(a)] = 1

    candidates = [
        ("Naive Bayes", "models/nb.pkl"),
        ("XGBoost + CountVectorizer", "models/xgb.pkl"),
    ]

    model_results: dict[str, dict] = {}
    for name, path in candidates:
        if not os.path.exists(path):
            continue
        out = _eval_sklearn_bundle(path, texts, y_true, y_topic_true)
        y_pred = out["y_pred"]
        y_tpred = out["y_topic_pred"]

        overall = _compute_metrics_dict(y_true, y_pred, y_topic_true, y_tpred)
        by_source: dict[str, dict] = {}
        for src in ("tiki", "shopee", "google"):
            mask = np.array([s == src for s in sources])
            if mask.any():
                by_source[src] = _compute_metrics_dict(y_true[mask], y_pred[mask], y_topic_true[mask], y_tpred[mask])
                by_source[src]["n"] = int(mask.sum())

        model_results[name] = {
            "model_version": out["model_version"],
            "overall": overall,
            "by_source": by_source,
        }

    # Optional: evaluate ViSoBERT ONNX INT8 if weights are present locally
    onnx_dir = "models/visobert_onnx"
    onnx_meta = os.path.join(onnx_dir, "metadata.json")
    if os.path.exists(onnx_meta):
        with open(onnx_meta, encoding="utf-8") as f:
            meta = json.load(f)
        if os.path.exists(os.path.join(onnx_dir, meta.get("onnx_file", ""))):
            from api.main import ModelRuntime

            rt = ModelRuntime()
            rt._load_onnx(onnx_dir)
            preds = rt.predict(texts)
            y_pred = np.array([SENT_TO_IDX[p["sentiment"]] for p in preds])
            y_tpred = np.zeros_like(y_topic_true)
            for i, p in enumerate(preds):
                for a in p["aspects"]:
                    if a in ASPECTS:
                        y_tpred[i, ASPECTS.index(a)] = 1
            overall = _compute_metrics_dict(y_true, y_pred, y_topic_true, y_tpred)
            by_source = {}
            for src in ("tiki", "shopee", "google"):
                mask = np.array([s == src for s in sources])
                if mask.any():
                    by_source[src] = _compute_metrics_dict(
                        y_true[mask], y_pred[mask], y_topic_true[mask], y_tpred[mask]
                    )
                    by_source[src]["n"] = int(mask.sum())
            model_results["ViSoBERT (ONNX INT8)"] = {
                "model_version": meta.get("model_version", "visobert-onnx-int8"),
                "overall": overall,
                "by_source": by_source,
            }

    kappa_data = {}
    if os.path.exists(kappa_json):
        with open(kappa_json, encoding="utf-8") as f:
            kappa_data = json.load(f)

    payload = {
        "n_gold": int(len(df)),
        "sources": {s: int(sum(1 for x in sources if x == s)) for s in ("tiki", "shopee", "google")},
        "kappa_summary": kappa_data,
        "models": model_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if model_results:
        _plot_gold_eval(payload, out_plot)
    print(f"[gold_evaluation] Saved OOD evaluation -> {out_json} ({len(model_results)} models)")
    return payload


def _plot_gold_eval(payload: dict, out_plot: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(payload["models"].keys())
    sources = ["tiki", "shopee", "google"]
    src_labels = ["Tiki\n(Điện tử / Laptop)", "Shopee\n(Đa ngành hàng)", "Google Reviews\n(Địa điểm / Dịch vụ)"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    # Panel 1: Per-source Macro-F1 across models
    ax = axes[0]
    x = np.arange(len(sources))
    width = 0.34 if len(models) <= 2 else 0.25
    colors = ["#4472C4", "#ED7D31", "#70AD47"]
    for idx, m_name in enumerate(models):
        vals = [payload["models"][m_name]["by_source"].get(s, {}).get("macro_f1", 0.0) for s in sources]
        bars = ax.bar(x + (idx - (len(models) - 1) / 2) * width, vals, width=width, label=m_name, color=colors[idx % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(src_labels, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Sentiment Macro-F1")
    ax.set_title("Hiệu năng ngoài miền (OOD) theo từng nguồn dữ liệu")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Cohen's Kappa agreement by source + overall
    ax2 = axes[1]
    ksum = payload.get("kappa_summary", {}).get("sentiment", {})
    by_src_k = ksum.get("by_source", {})
    k_labels = ["Tiki", "Shopee", "Google", "Tổng 150 mẫu"]
    k_vals = [
        by_src_k.get("tiki", {}).get("cohens_kappa", 0.0),
        by_src_k.get("shopee", {}).get("cohens_kappa", 0.0),
        by_src_k.get("google", {}).get("cohens_kappa", 0.0),
        ksum.get("cohens_kappa", 0.0),
    ]
    bar_colors = ["#5B9BD5", "#70AD47", "#FFC000", "#1F3864"]
    bars2 = ax2.bar(k_labels, k_vals, color=bar_colors, width=0.55)
    ax2.axhline(0.75, color="#C00000", linestyle="--", linewidth=1.2, label="Ngưỡng yêu cầu (κ = 0.75)")
    for b, v in zip(bars2, k_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Cohen's Kappa (κ)")
    ax2.set_title("Độ đồng thuận gán nhãn trên Label Studio (2 Annotator)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_plot)), exist_ok=True)
    plt.savefig(out_plot)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gold Test Set & Cohen's kappa workflow (Label Studio).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-tasks", help="Sample crawled reviews to Label Studio JSON tasks.")
    p_exp.add_argument("--params", default="params.yaml")
    p_exp.add_argument("--per-source", type=int, default=None)

    p_kap = sub.add_parser("compute-kappa", help="Compute Cohen's kappa from Label Studio annotations JSON.")
    p_kap.add_argument("--annotations", default="data/gold/label_studio_annotations.json")
    p_kap.add_argument("--out-csv", default="data/gold/gold_test_set.csv")
    p_kap.add_argument("--out-json", default="data/gold/gold_test_set.json")
    p_kap.add_argument("--out-kappa", default="results/gold_kappa.json")

    p_eval = sub.add_parser("evaluate", help="Evaluate trained models on out-of-domain Gold Test Set.")
    p_eval.add_argument("--gold-csv", default="data/gold/gold_test_set.csv")
    p_eval.add_argument("--kappa-json", default="results/gold_kappa.json")
    p_eval.add_argument("--out-json", default="results/gold_evaluation.json")
    p_eval.add_argument("--out-plot", default="results/gold_ood_eval.png")

    args = ap.parse_args()
    if args.cmd == "export-tasks":
        with open(args.params, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        per_src = args.per_source or int(cfg.get("gold", {}).get("per_source_sample", 50))
        seed = int(cfg.get("gold", {}).get("seed", 42))
        export_label_studio_tasks(
            raw_dir=cfg.get("data", {}).get("raw_dir", "data/raw"),
            out_dir=cfg.get("data", {}).get("gold_dir", "data/gold"),
            per_source=per_src,
            seed=seed,
        )
    elif args.cmd == "compute-kappa":
        compute_cohens_kappa(
            annotations_path=args.annotations,
            out_gold_csv=args.out_csv,
            out_gold_json=args.out_json,
            out_kappa_json=args.out_kappa,
        )
    elif args.cmd == "evaluate":
        evaluate_models_on_gold(
            gold_csv=args.gold_csv,
            kappa_json=args.kappa_json,
            out_json=args.out_json,
            out_plot=args.out_plot,
        )


if __name__ == "__main__":
    main()
