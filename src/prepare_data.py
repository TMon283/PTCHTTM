"""Data preparation stage: download UIT-ViSFD, audit cross-split leakage, normalize & segment.

Reads parameters from params.yaml so DVC (`dvc repro`) reproduces every output deterministically.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.vi_preprocess import preprocess

ASPECT_RE = re.compile(r"\{([^#}]+)#([^}]+)\}")
POL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
SENT_LABELS = ["tiêu cực", "trung tính", "tích cực"]


def download_uit_visfd(url: str, raw_dir: str) -> str:
    """Download and extract UIT-ViSFD Train/Dev/Test CSVs if not already present."""
    ds_dir = os.path.join(raw_dir, "uit_visfd")
    os.makedirs(ds_dir, exist_ok=True)
    expected = [os.path.join(ds_dir, f"{s}.csv") for s in ("train", "dev", "test")]
    if all(os.path.exists(p) for p in expected):
        return ds_dir

    zip_path = os.path.join(ds_dir, "UIT-ViSFD.zip")
    if not os.path.exists(zip_path):
        print(f"[prepare_data] Downloading UIT-ViSFD from {url} ...", flush=True)
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            f.write(r.content)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = os.path.basename(member).lower()
            if base in ("train.csv", "dev.csv", "test.csv"):
                target = os.path.join(ds_dir, base)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())

    if not all(os.path.exists(p) for p in expected):
        raise FileNotFoundError(f"Expected train.csv/dev.csv/test.csv inside {ds_dir}")
    return ds_dir


def derive_sentiment_from_aspects(pairs: list[tuple[str, str]]) -> float:
    """Derive document-level sentiment from aspect-level polarities cleanly.

    Rule:
      - Count positive (2), neutral (1), negative (0) aspect polarities.
      - Only equal positive and negative counts (with >0 each) resolve to neutral (1).
      - If positive ties with neutral (no negative), resolve to positive (2).
      - If negative ties with neutral (no positive), resolve to negative (0).
    """
    vals = [POL_MAP[p] for _, p in pairs if p in POL_MAP]
    if not vals:
        return np.nan
    c = Counter(vals)
    pos, neu, neg = c[2], c[1], c[0]
    if pos > 0 and neg > 0 and pos == neg:
        return 1
    if pos >= neg and pos >= neu and pos > 0:
        return 2
    if neg > pos and neg >= neu:
        return 0
    return 1


def parse_visfd_df(df: pd.DataFrame) -> pd.DataFrame:
    col = lambda *names: next((n for n in names if n in df.columns), None)
    tcol = col("comment", "text", "sentence", "content")
    scol = col("n_star", "star", "rating")
    lcol = col("label", "labels")
    dcol = col("date_time", "created_at")

    out = pd.DataFrame({"text": df[tcol].astype(str).str.strip()})
    pairs = df[lcol].astype(str).map(
        lambda s: [(a.strip().upper(), p.strip().lower()) for a, p in ASPECT_RE.findall(s)]
    )
    out["aspects"] = pairs.map(lambda ps: "|".join(sorted({a for a, _ in ps if a != "OTHERS"})))
    out["sent_content"] = pairs.map(derive_sentiment_from_aspects)
    if scol:
        out["star"] = pd.to_numeric(df[scol], errors="coerce")
        out["sent_star"] = out["star"].map(
            lambda s: np.nan if pd.isna(s) else (0 if s <= 2 else 1 if s == 3 else 2)
        )
    else:
        out["star"], out["sent_star"] = np.nan, np.nan
    out["created_at"] = df[dcol].astype(str) if dcol else ""
    out["sentiment"] = out["sent_content"].fillna(out["sent_star"])
    return out


def prepare_all(params_path: str = "params.yaml") -> dict:
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    proc_dir = data_cfg.get("processed_dir", "data/processed")
    min_len = int(data_cfg.get("min_text_len", 2))
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    ds_dir = download_uit_visfd(data_cfg["uit_visfd_url"], raw_dir)

    splits: dict[str, pd.DataFrame] = {}
    split_stats: dict[str, dict] = {}
    t0 = time.time()

    for name in ("train", "dev", "test"):
        raw_df = pd.read_csv(os.path.join(ds_dir, f"{name}.csv"))
        df = parse_visfd_df(raw_df)
        n_raw = len(df)
        df = df[df["sentiment"].notna() & (df["text"].str.len() >= min_len)].copy()
        df["sentiment"] = df["sentiment"].astype(int)
        df["norm"] = df["text"].map(lambda x: preprocess(x, use_segment=False))
        df = df[df["norm"].str.len() >= min_len].copy()
        before_in_dedup = len(df)
        df = df.drop_duplicates(subset=["norm"]).reset_index(drop=True)
        in_split_dups = before_in_dedup - len(df)
        splits[name] = df
        split_stats[name] = {
            "raw": int(n_raw),
            "after_clean": int(before_in_dedup),
            "in_split_duplicates_removed": int(in_split_dups),
        }

    # Explicit cross-split leakage removal: remove any review from dev/test whose normalized
    # text already appears in train (and from test if present in dev).
    train_norms = set(splits["train"]["norm"])
    dev_overlap = splits["dev"]["norm"].isin(train_norms)
    n_dev_leak = int(dev_overlap.sum())
    splits["dev"] = splits["dev"][~dev_overlap].reset_index(drop=True)

    train_dev_norms = train_norms | set(splits["dev"]["norm"])
    test_overlap = splits["test"]["norm"].isin(train_dev_norms)
    n_test_leak = int(test_overlap.sum())
    splits["test"] = splits["test"][~test_overlap].reset_index(drop=True)

    split_stats["train"]["cross_split_leakage_removed"] = 0
    split_stats["dev"]["cross_split_leakage_removed"] = n_dev_leak
    split_stats["test"]["cross_split_leakage_removed"] = n_test_leak

    # Segment with fixed clause-aware underthesea tokenizer
    for name, df in splits.items():
        df["seg"] = df["text"].map(lambda x: preprocess(x, use_segment=True))
        df["seg_nostop"] = df["text"].map(lambda x: preprocess(x, use_segment=True, remove_stopwords=True))
        split_stats[name]["kept"] = int(len(df))
        df.to_csv(os.path.join(proc_dir, f"{name}.csv"), index=False)

    preprocess_seconds = round(time.time() - t0, 1)

    # Derive aspects strictly from TRAIN split (prevent label leakage from test)
    aspects = sorted(
        {a for row in splits["train"]["aspects"] for a in str(row).split("|") if a}
    )

    all_df = pd.concat(
        [splits[k].assign(split=k) for k in ("train", "dev", "test")],
        ignore_index=True,
    )
    all_df.head(30)[["text", "norm", "seg", "star", "sentiment", "aspects"]].to_csv(
        "results/preprocess_examples.csv", index=False
    )

    # Summarize crawled sources (Tiki, Shopee, Google)
    crawled_counts: dict[str, int] = {}
    for src_name in ("tiki", "shopee", "google"):
        p = os.path.join(raw_dir, f"{src_name}.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                crawled_counts[src_name] = sum(1 for line in f if line.strip())
        else:
            crawled_counts[src_name] = 0

    summary = {
        "split_sizes": split_stats,
        "aspects": aspects,
        "preprocess_seconds": preprocess_seconds,
        "preprocess_stats": {
            "n_reviews": int(len(all_df)),
            "avg_words_raw": float(all_df["text"].str.split().str.len().mean()),
            "avg_words_norm": float(all_df["norm"].str.split().str.len().mean()),
            "avg_tokens_seg": float(all_df["seg"].str.split().str.len().mean()),
            "vocab_raw": len({w for t in all_df["text"].str.lower() for w in t.split()}),
            "vocab_norm": len({w for t in all_df["norm"] for w in t.split()}),
            "vocab_seg": len({w for t in all_df["seg"] for w in t.split()}),
            "pct_with_emoji_token": float(all_df["norm"].str.contains("emo_").mean() * 100),
        },
        "crawled_sources": crawled_counts,
    }
    with open(os.path.join(proc_dir, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[prepare_data] Done in {preprocess_seconds}s -> {split_stats}", flush=True)
    return summary


if __name__ == "__main__":
    prepare_all()
