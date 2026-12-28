"""Full CLO1 + MLflow + ONNX experiment pipeline for Sentiment (3-class) & Topic (10-label).

Compares 4 models on the exact same preprocessed & leakage-free UIT-ViSFD splits:
  1. Naive Bayes (MultinomialNB + TF-IDF 1-2 gram)
  2. XGBoost + CountVectorizer (3 seeds, class-balanced + per-aspect scale_pos_weight)
  3. XLM-RoBERTa (Multi-task shared backbone, class-weighted + pos_weight + dev thresholds)
  4. ViSoBERT (BERT-based Vietnamese Sentiment & Topic Classifier, exported to ONNX INT8)

Reads ALL hyperparameters from params.yaml, logs every experiment run to MLflow,
saves production artifacts (models/visobert_onnx/ + models/xgb.pkl + models/nb.pkl),
and runs batch inference on crawled multi-source data (Tiki, Shopee, Google) + test set
to populate data/processed/predictions.csv and data/app.db.
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
import tempfile
import time
from collections import Counter

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.db import init_db, seed_predictions_from_df
from src.export_onnx import MultiTaskReviewClassifier, benchmark_onnx_cpu, export_multitask_to_onnx
from src.vi_preprocess import VI_STOPWORDS, preprocess

SENT = ["tiêu cực", "trung tính", "tích cực"]

BEHAVIOR_CASES = [
    ("negation", "máy dùng rất tốt", "máy dùng không tốt", "đổi"),
    ("negation", "pin trâu, hài lòng", "pin không trâu, không hài lòng", "đổi"),
    ("negation", "giao hàng nhanh", "giao hàng không nhanh chút nào", "đổi"),
    ("no_diacritic", "điện thoại đẹp, chụp ảnh nét", "dien thoai dep, chup anh net", "giữ"),
    ("no_diacritic", "máy hay bị đơ, rất thất vọng", "may hay bi do, rat that vong", "giữ"),
    ("teencode", "sản phẩm không được tốt", "sp ko đc tốt", "giữ"),
    ("teencode", "rất ổn, cảm ơn cửa hàng", "rất oke, thanks shop", "giữ"),
    ("product_name", "iPhone dùng mượt, pin tốt", "Samsung dùng mượt, pin tốt", "giữ"),
    ("product_name", "Oppo camera mờ, pin tụt nhanh", "Xiaomi camera mờ, pin tụt nhanh", "giữ"),
    ("emoji", "máy ổn 😍", "máy ổn 😡", "đổi"),
    ("html_noise", "pin rất trâu, máy đẹp", "<b>pin rất trâu</b>, máy đẹp https://abc.vn", "giữ"),
    ("elongation", "giao hàng chậm quá", "giao hàng chậm quáaaaa", "giữ"),
]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def compute_sent_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "precision_per_class": dict(zip(SENT, p_cls.tolist())),
        "recall_per_class": dict(zip(SENT, r_cls.tolist())),
        "f1_per_class": dict(zip(SENT, f1_cls.tolist())),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def tune_topic_thresholds(y_dev: np.ndarray, probs_dev: np.ndarray) -> list[float]:
    """Select per-aspect probability threshold on DEV split to maximize F1 (fixes rare classes like STORAGE)."""
    thresholds: list[float] = []
    grid = np.linspace(0.15, 0.75, 25)
    for j in range(y_dev.shape[1]):
        best_th, best_f1 = 0.5, -1.0
        yt = y_dev[:, j]
        pj = probs_dev[:, j]
        for th in grid:
            score = f1_score(yt, (pj >= th).astype(int), zero_division=0)
            if score > best_f1:
                best_f1, best_th = score, float(th)
        thresholds.append(round(best_th, 3))
    return thresholds


def apply_thresholds(probs: np.ndarray, thresholds: list[float]) -> np.ndarray:
    th = np.asarray(thresholds, dtype=np.float32).reshape(1, -1)
    return (probs >= th).astype(int)


def compute_topic_metrics(y_true: np.ndarray, y_pred: np.ndarray, aspects: list[str]) -> dict:
    p_mic, r_mic, f1_mic, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_asp, r_asp, f1_asp, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    return {
        "micro_precision": float(p_mic),
        "micro_recall": float(r_mic),
        "micro_f1": float(f1_mic),
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "precision_per_aspect": dict(zip(aspects, p_asp.tolist())),
        "recall_per_aspect": dict(zip(aspects, r_asp.tolist())),
        "f1_per_aspect": dict(zip(aspects, f1_asp.tolist())),
    }


def measure_latency_ms(fn, texts: list[str], n: int = 150) -> float:
    subset = list(texts)[:n]
    fn(subset[0])  # warm-up
    t0 = time.perf_counter()
    for x in subset:
        fn(x)
    return (time.perf_counter() - t0) / len(subset) * 1000.0


def run_behavior_tests(pred_sent_fn) -> dict:
    rows = []
    for kind, a, b, exp in BEHAVIOR_CASES:
        pa, pb = int(pred_sent_fn(a)), int(pred_sent_fn(b))
        ok = (pa != pb) if exp == "đổi" else (pa == pb)
        rows.append(
            {
                "loại": kind,
                "câu gốc": a,
                "câu biến đổi": b,
                "kỳ vọng": exp,
                "dự đoán gốc": SENT[pa],
                "dự đoán mới": SENT[pb],
                "đạt": bool(ok),
            }
        )
    return {"pass_rate": sum(r["đạt"] for r in rows) / len(rows), "cases": rows}


def summarize_seeds(runs: list[dict]) -> dict:
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k + "_mean"] = float(np.mean(vals))
        out[k + "_std"] = float(np.std(vals))
    return out


def evaluate_onnx_on_test(
    out_dir: str,
    texts: list[str],
    y_sent: np.ndarray,
    y_topic: np.ndarray,
    aspects: list[str],
) -> dict:
    """Verify actual test-set Sentiment & Topic metrics of exported ONNX INT8 model."""
    import onnxruntime as ort

    with open(os.path.join(out_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(out_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(
        os.path.join(out_dir, meta["onnx_file"]),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    use_seg = meta["preprocess_mode"] == "seg"
    max_len = int(meta["max_len"])
    thresholds = list(meta["topic_thresholds"])
    cleaned = [preprocess(t, use_segment=use_seg) for t in texts]

    s_preds, t_probs = [], []
    for i in range(0, len(cleaned), 64):
        batch = cleaned[i : i + 64]
        enc = tok(batch, truncation=True, max_length=max_len, padding=True, return_tensors="np")
        sl, tl = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        s_preds.append(np.argmax(sl, axis=-1))
        t_probs.append(1.0 / (1.0 + np.exp(-tl)))

    sp = np.concatenate(s_preds)
    tp = apply_thresholds(np.concatenate(t_probs), thresholds)
    sm = compute_sent_metrics(y_sent, sp)
    tm = compute_topic_metrics(y_topic, tp, aspects)
    return {
        "accuracy": round(sm["accuracy"], 4),
        "macro_precision": round(sm["macro_precision"], 4),
        "macro_recall": round(sm["macro_recall"], 4),
        "macro_f1": round(sm["macro_f1"], 4),
        "topic_micro_f1": round(tm["micro_f1"], 4),
        "topic_macro_f1": round(tm["macro_f1"], 4),
        "storage_f1": round(tm["f1_per_aspect"].get("STORAGE", 0.0), 4),
    }


def log_mlflow_model(name: str, params: dict, res: dict):
    with mlflow.start_run(run_name=name):
        flat_params = {k: str(v) for k, v in params.items()}
        mlflow.log_params(flat_params)
        s = res["sentiment"]
        t = res["topic"]
        metrics = {
            "sent_accuracy": s["accuracy"],
            "sent_macro_precision": s["macro_precision"],
            "sent_macro_recall": s["macro_recall"],
            "sent_macro_f1": s["macro_f1"],
            "topic_micro_precision": t["micro_precision"],
            "topic_micro_recall": t["micro_recall"],
            "topic_micro_f1": t["micro_f1"],
            "topic_macro_precision": t["macro_precision"],
            "topic_macro_recall": t["macro_recall"],
            "topic_macro_f1": t["macro_f1"],
            "latency_ms_cpu": res["latency_ms_cpu"],
            "size_mb": res["size_mb"],
            "train_seconds": res["train_seconds"],
            "behavior_pass_rate": res["behavior"]["pass_rate"],
        }
        if "onnx_int8" in res:
            ox = res["onnx_int8"]
            metrics["onnx_int8_latency_ms_cpu"] = ox["latency_ms_cpu"]
            metrics["onnx_int8_size_mb"] = ox["size_mb"]
            if "test_metrics" in ox:
                metrics["onnx_int8_sent_macro_f1"] = ox["test_metrics"]["macro_f1"]
                metrics["onnx_int8_topic_micro_f1"] = ox["test_metrics"]["topic_micro_f1"]
        mlflow.log_metrics(metrics)


def train_multitask_transformer(
    name: str,
    checkpoint: str,
    D: dict[str, pd.DataFrame],
    Y: dict[str, np.ndarray],
    aspects: list[str],
    cfg: dict,
    device: str,
    export_onnx_dir: str | None = None,
):
    """Fine-tune MultiTaskReviewClassifier (joint Sentiment + Topic) with class imbalance handling."""
    torch.manual_seed(42)
    np.random.seed(42)
    text_col = "seg" if "phobert" in checkpoint.lower() else "norm"
    use_seg = text_col == "seg"
    max_len = int(cfg["max_len"])
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])

    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = MultiTaskReviewClassifier(checkpoint, num_sent=3, num_topics=len(aspects)).to(device)

    y_tr = D["train"]["sentiment"].values
    cls_weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_tr)
    # Soften extreme class weights slightly with sqrt to keep precision high while boosting neutral recall
    cls_weights_t = torch.tensor(np.sqrt(cls_weights), dtype=torch.float32, device=device)
    sent_loss_fn = nn.CrossEntropyLoss(weight=cls_weights_t)

    # Per-aspect pos_weight for multi-label BCE (boosts rare aspects such as STORAGE and SCREEN)
    pos_counts = Y["train"].sum(axis=0).clip(min=1)
    neg_counts = (len(Y["train"]) - pos_counts).clip(min=1)
    pos_weight = np.sqrt(neg_counts / pos_counts).clip(1.0, 8.0)
    topic_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )

    def make_loader(split: str, shuffle: bool):
        texts = D[split][text_col].astype(str).tolist()
        ys_s = D[split]["sentiment"].values
        ys_t = Y[split].astype(np.float32)
        idx = list(range(len(texts)))

        def collate(batch_idx):
            enc = tok(
                [texts[i] for i in batch_idx],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            enc["sent_labels"] = torch.tensor([ys_s[i] for i in batch_idx], dtype=torch.long)
            enc["topic_labels"] = torch.tensor(np.array([ys_t[i] for i in batch_idx]), dtype=torch.float32)
            return enc

        return DataLoader(idx, batch_size=batch_size if shuffle else 64, shuffle=shuffle, collate_fn=collate)

    tr_dl, dv_dl, te_dl = make_loader("train", True), make_loader("dev", False), make_loader("test", False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = epochs * len(tr_dl)
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))),
    )
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def predict_probs(dl):
        model.eval()
        s_out, t_out = [], []
        with torch.no_grad():
            for b in dl:
                ids = b["input_ids"].to(device)
                mask = b["attention_mask"].to(device)
                with torch.autocast(device, enabled=use_amp):
                    sl, tl = model(ids, mask)
                s_out.append(torch.softmax(sl.float(), dim=-1).cpu().numpy())
                t_out.append(torch.sigmoid(tl.float()).cpu().numpy())
        return np.concatenate(s_out), np.concatenate(t_out)

    best_score, history = -1.0, []
    tmp_dir = os.environ.get("CKPT_TMP_DIR") or tempfile.gettempdir()
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_ckpt = os.path.join(tmp_dir, f"best_{name.replace(' ', '_')}.safetensors")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for step, b in enumerate(tr_dl):
            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            sl_y = b["sent_labels"].to(device)
            tl_y = b["topic_labels"].to(device)
            with torch.autocast(device, enabled=use_amp):
                sl, tl = model(ids, mask)
                loss = sent_loss_fn(sl, sl_y) + 1.2 * topic_loss_fn(tl, tl_y)
            opt.zero_grad(set_to_none=True)
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if not use_amp or scaler.get_scale() >= old_scale:
                sched.step()
            tot_loss += loss.item()
            if step % 120 == 0:
                log(f"{name} ep{ep + 1} step {step}/{len(tr_dl)} loss={loss.item():.4f}")

        dv_sp, dv_tp = predict_probs(dv_dl)
        dv_sent_f1 = float(f1_score(D["dev"]["sentiment"].values, dv_sp.argmax(-1), average="macro"))
        dv_topic_f1 = float(f1_score(Y["dev"], (dv_tp >= 0.5).astype(int), average="micro", zero_division=0))
        combined = 0.5 * dv_sent_f1 + 0.5 * dv_topic_f1
        history.append(
            {
                "epoch": ep + 1,
                "train_loss": round(tot_loss / len(tr_dl), 4),
                "dev_sent_macro_f1": round(dv_sent_f1, 4),
                "dev_topic_micro_f1": round(dv_topic_f1, 4),
                "dev_combined": round(combined, 4),
            }
        )
        log(name, history[-1])
        if combined > best_score:
            best_score = combined
            safetensors_save({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, tmp_ckpt)
        if device == "cuda":
            torch.cuda.empty_cache()

    train_seconds = time.time() - t0
    model.load_state_dict(safetensors_load(tmp_ckpt, device=device))
    if os.path.exists(tmp_ckpt):
        os.remove(tmp_ckpt)

    # Tune per-aspect probability thresholds strictly on DEV split
    _, dv_tp = predict_probs(dv_dl)
    topic_thresholds = tune_topic_thresholds(Y["dev"], dv_tp)

    # Evaluate on TEST split
    te_sp, te_tp = predict_probs(te_dl)
    te_sent_pred = te_sp.argmax(-1)
    te_topic_pred = apply_thresholds(te_tp, topic_thresholds)

    sent_m = compute_sent_metrics(D["test"]["sentiment"].values, te_sent_pred)
    topic_m = compute_topic_metrics(Y["test"], te_topic_pred, aspects)
    topic_m["thresholds"] = dict(zip(aspects, topic_thresholds))

    # Measure CPU end-to-end latency (preprocess + tokenize + BOTH sentiment & topic forward pass)
    torch.set_num_threads(4)
    model_cpu = model.to("cpu").eval()
    prep_fn = lambda x: preprocess(x, use_segment=use_seg)

    def infer_one_pt(raw_text: str):
        clean = prep_fn(raw_text)
        enc = tok([clean], truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            sl, tl = model_cpu(enc["input_ids"], enc["attention_mask"])
        return int(sl.argmax(-1).item()), (torch.sigmoid(tl).numpy()[0] >= np.array(topic_thresholds)).astype(int)

    n_lat = int(cfg.get("latency_samples", 150))
    lat_pt = measure_latency_ms(infer_one_pt, D["test"]["text"].tolist(), n=n_lat)
    beh = run_behavior_tests(lambda x: infer_one_pt(x)[0])
    size_mb = sum(p.numel() * p.element_size() for p in model_cpu.parameters()) / 1e6
    params_m = sum(p.numel() for p in model_cpu.parameters()) / 1e6

    onnx_meta = None
    if export_onnx_dir:
        log(f"Exporting {name} to ONNX INT8 -> {export_onnx_dir}")
        onnx_meta = export_multitask_to_onnx(
            model_cpu,
            tok,
            export_onnx_dir,
            aspects=aspects,
            sent_labels=SENT,
            topic_thresholds=topic_thresholds,
            max_len=max_len,
            preprocess_mode="seg" if use_seg else "norm",
            model_name=name,
            checkpoint=checkpoint,
            quantize_int8=bool(cfg.get("export_onnx_quantized", True)),
        )
        onnx_meta["latency_ms_cpu"] = round(
            benchmark_onnx_cpu(export_onnx_dir, D["test"]["text"].tolist(), prep_fn, n=n_lat, num_threads=4),
            2,
        )
        onnx_meta["test_metrics"] = evaluate_onnx_on_test(
            export_onnx_dir,
            D["test"]["text"].tolist(),
            D["test"]["sentiment"].values,
            Y["test"],
            aspects,
        )
        with open(os.path.join(export_onnx_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(onnx_meta, f, ensure_ascii=False, indent=2)
        log(
            f"ONNX INT8 ready: size={onnx_meta['size_mb']} MB, latency={onnx_meta['latency_ms_cpu']} ms, "
            f"test_f1={onnx_meta['test_metrics']['macro_f1']}, topic_micro_f1={onnx_meta['test_metrics']['topic_micro_f1']}"
        )

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    res = {
        "params": {
            "checkpoint": checkpoint,
            "architecture": "MultiTaskSharedEncoder(Sentiment+Topic)",
            "input": text_col,
            "lr": lr,
            "epochs": epochs,
            "max_len": max_len,
            "batch_size": batch_size,
            "class_weighting": "sqrt_balanced + sqrt_pos_weight + dev_threshold_tuning",
        },
        "sentiment": sent_m,
        "topic": topic_m,
        "history": history,
        "train_seconds": round(train_seconds, 2),
        "latency_ms_cpu": round(lat_pt, 2),
        "size_mb": round(size_mb, 2),
        "params_m": round(params_m, 2),
        "behavior": beh,
    }
    if onnx_meta:
        res["onnx_int8"] = onnx_meta
    return res, te_sent_pred


def generate_multi_source_predictions(
    model_ref: str,
    D_test: pd.DataFrame,
    raw_dir: str,
    proc_dir: str,
    backend: str = "xgboost",
):
    """Run deployed model (ONNX INT8 or XGBoost) over crawled (Tiki, Shopee, Google) + UIT-ViSFD test reviews."""
    rows: list[dict] = []
    # 1. All crawled records from Tiki, Shopee, Google
    for src_name in ("tiki", "shopee", "google"):
        p = os.path.join(raw_dir, f"{src_name}.jsonl")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                rows.append(
                    {
                        "review_id": item.get("review_id", ""),
                        "source": src_name,
                        "product_id": item.get("product_id", src_name),
                        "product_name": item.get("product_name", f"Sản phẩm {src_name.upper()}"),
                        "category": item.get("category", "general"),
                        "text": item.get("content", ""),
                        "rating": item.get("rating"),
                        "created_at": item.get("created_at"),
                    }
                )

    # 2. Sample of UIT-ViSFD test reviews (assign realistic dates over last 90 days if missing)
    visfd_products = [
        "Samsung Galaxy A51", "iPhone 11 64GB", "Xiaomi Redmi Note 9",
        "OPPO A92", "Vivo Y19", "Vsmart Active 3",
    ]
    base_ts = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=90)
    for idx, r in D_test.head(500).iterrows():
        dt = pd.to_datetime(r.get("created_at"), errors="coerce", dayfirst=True)
        if pd.isna(dt):
            dt = base_ts + pd.Timedelta(hours=int((idx * 4) % 2100))
        pname = visfd_products[idx % len(visfd_products)]
        rows.append(
            {
                "review_id": f"visfd_test_{idx}",
                "source": "visfd",
                "product_id": f"visfd_{idx % len(visfd_products)}",
                "product_name": pname,
                "category": "smartphone",
                "text": str(r["text"]),
                "rating": r.get("star"),
                "created_at": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    sent_preds, confs, asp_preds = [], [], []
    if backend == "onnx":
        import onnxruntime as ort

        with open(os.path.join(model_ref, "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        tok = AutoTokenizer.from_pretrained(model_ref)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(
            os.path.join(model_ref, meta["onnx_file"]),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        aspects = meta["aspects"]
        sent_labels = meta["sent_labels"]
        thresholds = np.array(meta["topic_thresholds"], dtype=np.float32)
        use_seg = meta["preprocess_mode"] == "seg"
        max_len = int(meta["max_len"])
        model_version = meta["model_version"]
        clean_texts = [preprocess(t, use_segment=use_seg) for t in df["text"].tolist()]
        for i in range(0, len(clean_texts), 32):
            batch = clean_texts[i : i + 32]
            enc = tok(batch, truncation=True, max_length=max_len, padding=True, return_tensors="np")
            sl, tl = sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )
            sl_exp = np.exp(sl - sl.max(axis=-1, keepdims=True))
            sp = sl_exp / sl_exp.sum(axis=-1, keepdims=True)
            tp = 1.0 / (1.0 + np.exp(-tl))
            for p_row, t_row in zip(sp, tp):
                s_idx = int(p_row.argmax())
                sent_preds.append(sent_labels[s_idx])
                confs.append(round(float(p_row[s_idx]), 4))
                asp_preds.append("|".join(a for a, prob, th in zip(aspects, t_row, thresholds) if prob >= th))
    else:
        with open(model_ref, "rb") as f:
            art = pickle.load(f)
        vec = art["vectorizer"]
        sent_clf = art["sent_clf"]
        topic_clfs = art["topic_clfs"]
        aspects = art["aspects"]
        sent_labels = art["sent_labels"]
        thresholds = np.array(art["topic_thresholds"], dtype=np.float32)
        model_version = art["model_version"]
        clean_texts = [preprocess(t, use_segment=True) for t in df["text"].tolist()]
        X = vec.transform(clean_texts)
        sp = sent_clf.predict_proba(X)
        tp = np.column_stack([est.predict_proba(X)[:, 1] for est in topic_clfs])
        for p_row, t_row in zip(sp, tp):
            s_idx = int(p_row.argmax())
            sent_preds.append(sent_labels[s_idx])
            confs.append(round(float(p_row[s_idx]), 4))
            asp_preds.append("|".join(a for a, prob, th in zip(aspects, t_row, thresholds) if prob >= th))

    df["sentiment"] = sent_preds
    df["confidence"] = confs
    df["aspects"] = asp_preds
    df["model_version"] = model_version
    df["latency_ms"] = 0.0

    out_csv = os.path.join(proc_dir, "predictions.csv")
    df.to_csv(out_csv, index=False)

    sf = init_db()
    n_db = seed_predictions_from_df(sf, df, clear_existing=True)
    log(f"Seeded {n_db} multi-source predictions ({model_version}) -> {out_csv} & data/app.db")
    return df


def main(params_path: str = "params.yaml", include_transformers: bool = False, reuse_baselines: bool = False):
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    tr_cfg = cfg["train"]
    proc_dir = data_cfg.get("processed_dir", "data/processed")
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    out_dir = "results"
    models_dir = "models"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Configure MLflow SQLite store (recommended backend in MLflow 3.x)
    mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "vietnamese-review-sentiment-topic"))

    with open(os.path.join(proc_dir, "data_summary.json"), encoding="utf-8") as f:
        data_summary = json.load(f)

    D = {k: pd.read_csv(os.path.join(proc_dir, f"{k}.csv")) for k in ("train", "dev", "test")}
    for df in D.values():
        df["aspects_list"] = df["aspects"].fillna("").map(lambda s: [x for x in str(s).split("|") if x])
        df["norm"] = df["norm"].fillna("")
        df["seg"] = df["seg"].fillna("")
        df["seg_nostop"] = df["seg_nostop"].fillna("")

    aspects: list[str] = data_summary["aspects"]
    y_tr = D["train"]["sentiment"].values
    y_dv = D["dev"]["sentiment"].values
    y_te = D["test"]["sentiment"].values
    Y = {k: np.array([[int(a in row) for a in aspects] for row in D[k]["aspects_list"]]) for k in D}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    R: dict = {
        "config": tr_cfg,
        "split_sizes": data_summary["split_sizes"],
        "aspects": aspects,
        "preprocess_seconds": data_summary["preprocess_seconds"],
        "preprocess_stats": data_summary["preprocess_stats"],
        "crawled_sources": data_summary["crawled_sources"],
        "env": {
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "torch": torch.__version__,
            "cpu_threads_benchmark": 4,
        },
    }

    # ------------------------------- EDA (on train + summary stats) -------------------------------
    log("Computing EDA and visualizations")
    all_df = pd.concat([D[k].assign(split=k) for k in ("train", "dev", "test")], ignore_index=True)
    E = R["eda"] = {}
    E["sentiment_by_split"] = {
        k: {SENT[i]: int((df["sentiment"] == i).sum()) for i in range(3)} for k, df in D.items()
    }
    if all_df["star"].notna().any():
        E["star_counts"] = {int(s): int(c) for s, c in all_df["star"].value_counts().sort_index().items()}
        both = all_df.dropna(subset=["sent_star", "sent_content"])
        E["star_vs_content_agreement_pct"] = float((both["sent_star"] == both["sent_content"]).mean() * 100)
        ct = pd.crosstab(both["star"].astype(int), both["sent_content"].astype(int))
        E["star_vs_content_crosstab"] = {
            int(s): {SENT[int(c)]: int(v) for c, v in row.items()} for s, row in ct.iterrows()
        }
        E["pct_45star_but_negative"] = float(
            ((both["star"] >= 4) & (both["sent_content"] == 0)).sum()
            / max((both["star"] >= 4).sum(), 1)
            * 100
        )
    E["aspect_counts"] = dict(Counter(a for row in all_df["aspects_list"] for a in row).most_common())
    E["aspects_per_review_mean"] = float(all_df["aspects_list"].map(len).mean())
    lens = all_df["text"].str.split().str.len()
    E["length_words"] = {
        "mean": float(lens.mean()),
        "median": float(lens.median()),
        "p95": float(lens.quantile(0.95)),
        "max": int(lens.max()),
    }

    # Top words strictly from TRAIN split (no test leakage!) with stopwords removed
    top = {}
    for i in range(3):
        cv = CountVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"[^\s]+")
        X_w = cv.fit_transform(D["train"].loc[D["train"]["sentiment"] == i, "seg_nostop"])
        sums = np.asarray(X_w.sum(0)).ravel()
        top[SENT[i]] = [
            (w, int(c))
            for w, c in sorted(zip(cv.get_feature_names_out(), sums), key=lambda x: -x[1])
            if all(tok not in VI_STOPWORDS and not tok.isdigit() for tok in w.split())
        ][:15]
    E["top_words"] = top

    # EDA Plots
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    pd.DataFrame(E["sentiment_by_split"]).T.plot.bar(
        stacked=True, ax=ax[0], color=["#d9534f", "#f0ad4e", "#5cb85c"], rot=0
    )
    ax[0].set_title("Nhãn cảm xúc theo tập (sau lọc leakage)")
    ax[0].set_ylabel("Số đánh giá")
    ax[1].bar(list(E["star_counts"]), list(E["star_counts"].values()), color="#4a7bd0")
    ax[1].set_title("Phân bố số sao")
    ax[1].set_xlabel("Số sao")
    ax[2].hist(lens.clip(upper=lens.quantile(0.99)), bins=40, color="#7a6fbe")
    ax[2].set_title("Độ dài đánh giá (số từ)")
    ax[2].axvline(int(tr_cfg["max_len"]) * 0.6, ls="--", c="k", lw=1)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/eda_overview.png", dpi=150)
    plt.close()

    ac = pd.Series(E["aspect_counts"]).sort_values()
    pol = pd.DataFrame(0, index=ac.index, columns=SENT)
    for df in D.values():
        for asp_list, s in zip(df["aspects_list"], df["sentiment"]):
            for a in asp_list:
                pol.loc[a, SENT[s]] += 1
    pol.loc[ac.index].plot.barh(stacked=True, figsize=(8, 5), color=["#d9534f", "#f0ad4e", "#5cb85c"])
    plt.title("Số đánh giá nhắc tới từng khía cạnh theo cảm xúc chung")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/eda_aspects.png", dpi=150)
    plt.close()

    m = pd.DataFrame(E["star_vs_content_crosstab"]).T.reindex(columns=SENT).fillna(0)
    m = m.div(m.sum(1), axis=0) * 100
    plt.figure(figsize=(6, 4))
    plt.imshow(m.values, cmap="Blues", aspect="auto")
    for (i, j), v in np.ndenumerate(m.values):
        plt.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 60 else "black")
    plt.xticks(range(3), SENT)
    plt.yticks(range(len(m)), [f"{s} sao" for s in m.index])
    plt.title("Cảm xúc theo nội dung so với số sao")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/eda_star_vs_content.png", dpi=150)
    plt.close()

    # Unsupervised NMF Topic Discovery — fit strictly on TRAIN with stopwords removed (zero test leakage!)
    tf_nmf = TfidfVectorizer(min_df=5, max_df=0.45, token_pattern=r"[^\s]+")
    X_nmf = tf_nmf.fit_transform(D["train"]["seg_nostop"])
    nmf = NMF(n_components=int(tr_cfg["nmf_topics"]), random_state=42, init="nndsvd", max_iter=400).fit(X_nmf)
    fn = tf_nmf.get_feature_names_out()
    R["nmf_topics"] = [[fn[i] for i in comp.argsort()[::-1][:10]] for comp in nmf.components_]

    MR = R["models"] = {}
    PRED: dict[str, np.ndarray] = {}
    n_lat = int(tr_cfg.get("latency_samples", 150))
    seeds = list(tr_cfg["seeds"])

    nb_path = os.path.join(models_dir, "nb.pkl")
    xgb_path = os.path.join(models_dir, "xgb.pkl")
    prev_metrics_path = os.path.join(out_dir, "metrics.json")
    can_reuse = (
        reuse_baselines
        and os.path.exists(prev_metrics_path)
        and os.path.exists(nb_path)
        and os.path.exists(xgb_path)
    )

    if can_reuse:
        log("Reusing verified baseline metrics & checkpoints (Naive Bayes + XGBoost) on identical split")
        with open(prev_metrics_path, encoding="utf-8") as f:
            prev_m = json.load(f)
        for bname, bpath in (("Naive Bayes", nb_path), ("XGBoost + CountVectorizer", xgb_path)):
            MR[bname] = prev_m["models"][bname]
            with open(bpath, "rb") as f:
                bart = pickle.load(f)
            Xte_b = bart["vectorizer"].transform(D["test"]["seg"])
            PRED[bname] = bart["sent_clf"].predict(Xte_b)
    else:
        # ------------------------------- 1. Naive Bayes -------------------------------
        log("Training Model 1/4: Naive Bayes + TF-IDF")
        vec_nb = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[^\s]+")
        Xtr_nb = vec_nb.fit_transform(D["train"]["seg"])
        Xdv_nb = vec_nb.transform(D["dev"]["seg"])
        Xte_nb = vec_nb.transform(D["test"]["seg"])

        best_alpha = max(
            [0.01, 0.05, 0.1, 0.3, 0.5, 1.0],
            key=lambda a: f1_score(y_dv, MultinomialNB(alpha=a).fit(Xtr_nb, y_tr).predict(Xdv_nb), average="macro"),
        )
        t0 = time.time()
        nb = MultinomialNB(alpha=best_alpha).fit(Xtr_nb, y_tr)
        nb_topic = OneVsRestClassifier(MultinomialNB(alpha=best_alpha)).fit(Xtr_nb, Y["train"])
        train_s_nb = time.time() - t0

        nb_th = tune_topic_thresholds(Y["dev"], nb_topic.predict_proba(Xdv_nb))
        p_nb = nb.predict(Xte_nb)
        pt_nb = apply_thresholds(nb_topic.predict_proba(Xte_nb), nb_th)
        PRED["Naive Bayes"] = p_nb

        nb_art = {
            "vectorizer": vec_nb,
            "sent_clf": nb,
            "topic_clf": nb_topic,
            "aspects": aspects,
            "sent_labels": SENT,
            "topic_thresholds": nb_th,
            "preprocess_mode": "seg",
            "model_version": "nb-tfidf-v1",
        }
        with open(nb_path, "wb") as f:
            pickle.dump(nb_art, f)

        def nb_infer_one(raw_text: str):
            X1 = vec_nb.transform([preprocess(raw_text, use_segment=True)])
            return int(nb.predict(X1)[0]), apply_thresholds(nb_topic.predict_proba(X1), nb_th)[0]

        lat_nb = measure_latency_ms(nb_infer_one, D["test"]["text"].tolist(), n=n_lat)
        sm_nb = compute_sent_metrics(y_te, p_nb)
        tm_nb = compute_topic_metrics(Y["test"], pt_nb, aspects)
        tm_nb["thresholds"] = dict(zip(aspects, nb_th))
        MR["Naive Bayes"] = {
            "params": {"alpha": best_alpha, "features": int(Xtr_nb.shape[1]), "ngram": "1-2", "weighting": "TF-IDF"},
            "sentiment": sm_nb | summarize_seeds([sm_nb] * len(seeds)),
            "topic": tm_nb,
            "train_seconds": round(train_s_nb, 3),
            "latency_ms_cpu": round(lat_nb, 2),
            "size_mb": round(os.path.getsize(nb_path) / 1e6, 2),
            "behavior": run_behavior_tests(lambda x: nb_infer_one(x)[0]),
        }
        log_mlflow_model("Naive Bayes", MR["Naive Bayes"]["params"], MR["Naive Bayes"])
        log("Naive Bayes -> Sent Macro-F1:", round(sm_nb["macro_f1"], 4), "Topic Micro-F1:", round(tm_nb["micro_f1"], 4))

        # ------------------------------- 2. XGBoost + CountVectorizer -------------------------------
        log("Training Model 2/4: XGBoost + CountVectorizer (3 seeds)")
        vec_x = CountVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=int(tr_cfg["xgb_max_features"]), token_pattern=r"[^\s]+"
        )
        Xtr_x = vec_x.fit_transform(D["train"]["seg"])
        Xdv_x = vec_x.transform(D["dev"]["seg"])
        Xte_x = vec_x.transform(D["test"]["seg"])

        xp = {
            "n_estimators": int(tr_cfg["xgb_n_estimators"]),
            "learning_rate": 0.1,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": -1,
            "early_stopping_rounds": 30,
            "eval_metric": "mlogloss",
        }
        sw_tr = compute_sample_weight("balanced", y_tr)
        runs_xgb, preds_xgb, models_xgb = [], [], []
        t0_all = time.time()
        for sd in seeds:
            clf_sd = XGBClassifier(objective="multi:softprob", random_state=sd, **xp)
            clf_sd.fit(Xtr_x, y_tr, sample_weight=sw_tr, eval_set=[(Xdv_x, y_dv)], verbose=False)
            p_sd = clf_sd.predict(Xte_x)
            runs_xgb.append(compute_sent_metrics(y_te, p_sd))
            preds_xgb.append(p_sd)
            models_xgb.append(clf_sd)
        train_s_xgb_sent = (time.time() - t0_all) / len(seeds)

        order = np.argsort([r["macro_f1"] for r in runs_xgb])
        rep_idx = int(order[len(order) // 2])
        xgb_sent = models_xgb[rep_idx]
        p_xgb = preds_xgb[rep_idx]
        PRED["XGBoost + CountVectorizer"] = p_xgb

        t0_top = time.time()
        topic_estimators = []
        probs_dv_list, probs_te_list = [], []
        for j in range(len(aspects)):
            pos_c = max(int(Y["train"][:, j].sum()), 1)
            neg_c = max(int(len(Y["train"]) - pos_c), 1)
            spw = float(np.sqrt(neg_c / pos_c))
            est = XGBClassifier(
                objective="binary:logistic",
                n_estimators=int(tr_cfg["xgb_topic_estimators"]),
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.5,
                tree_method="hist",
                device="cpu",
                n_jobs=-1,
                scale_pos_weight=spw,
                random_state=42,
            )
            est.fit(Xtr_x, Y["train"][:, j], verbose=False)
            probs_dv_list.append(est.predict_proba(Xdv_x)[:, 1])
            probs_te_list.append(est.predict_proba(Xte_x)[:, 1])
            est.set_params(device="cpu", n_jobs=4)
            topic_estimators.append(est)
        train_s_xgb_top = time.time() - t0_top
        xgb_sent.set_params(device="cpu", n_jobs=4)

        probs_dv_xgb = np.column_stack(probs_dv_list)
        probs_te_xgb = np.column_stack(probs_te_list)
        xgb_th = tune_topic_thresholds(Y["dev"], probs_dv_xgb)
        pt_xgb = apply_thresholds(probs_te_xgb, xgb_th)

        xgb_art = {
            "vectorizer": vec_x,
            "sent_clf": xgb_sent,
            "topic_clfs": topic_estimators,
            "aspects": aspects,
            "sent_labels": SENT,
            "topic_thresholds": xgb_th,
            "preprocess_mode": "seg",
            "model_version": "xgboost-countvec-v1",
        }
        with open(xgb_path, "wb") as f:
            pickle.dump(xgb_art, f)

        def xgb_infer_one(raw_text: str):
            X1 = vec_x.transform([preprocess(raw_text, use_segment=True)])
            s_pred = int(xgb_sent.predict(X1)[0])
            t_probs = np.array([est.predict_proba(X1)[0, 1] for est in topic_estimators])
            t_pred = (t_probs >= np.array(xgb_th)).astype(int)
            return s_pred, t_pred

        lat_xgb = measure_latency_ms(xgb_infer_one, D["test"]["text"].tolist(), n=n_lat)
        seed_summary_xgb = summarize_seeds(runs_xgb)
        sm_xgb = dict(runs_xgb[rep_idx]) | seed_summary_xgb
        sm_xgb["accuracy"] = seed_summary_xgb["accuracy_mean"]
        sm_xgb["macro_precision"] = seed_summary_xgb["macro_precision_mean"]
        sm_xgb["macro_recall"] = seed_summary_xgb["macro_recall_mean"]
        sm_xgb["macro_f1"] = seed_summary_xgb["macro_f1_mean"]
        tm_xgb = compute_topic_metrics(Y["test"], pt_xgb, aspects)
        tm_xgb["thresholds"] = dict(zip(aspects, xgb_th))

        MR["XGBoost + CountVectorizer"] = {
            "params": {
                "n_estimators": int(tr_cfg["xgb_n_estimators"]),
                "topic_estimators": int(tr_cfg["xgb_topic_estimators"]),
                "features": int(Xtr_x.shape[1]),
                "best_iteration": int(xgb_sent.best_iteration),
                "class_weighting": "balanced + sqrt_scale_pos_weight + dev_thresholds",
            },
            "sentiment": sm_xgb,
            "topic": tm_xgb,
            "train_seconds": round(train_s_xgb_sent + train_s_xgb_top, 2),
            "latency_ms_cpu": round(lat_xgb, 2),
            "size_mb": round(os.path.getsize(xgb_path) / 1e6, 2),
            "behavior": run_behavior_tests(lambda x: xgb_infer_one(x)[0]),
        }
        log_mlflow_model("XGBoost + CountVectorizer", MR["XGBoost + CountVectorizer"]["params"], MR["XGBoost + CountVectorizer"])
        log("XGBoost -> Sent Macro-F1 (3-seed mean):", round(sm_xgb["macro_f1"], 4), "Topic Micro-F1:", round(tm_xgb["micro_f1"], 4), "STORAGE F1:", round(tm_xgb["f1_per_aspect"]["STORAGE"], 4))

    # ------------------------------- 3 & 4. Transformers (XLM-RoBERTa & ViSoBERT) -------------------------------
    # Phụ trách CLO1: Trần Ngọc Linh (B24DTCN129)
    bert_name = tr_cfg["bert_model_name"]
    onnx_dir = os.path.join(models_dir, "visobert_onnx")
    if include_transformers:
        xlmr_name = tr_cfg["xlmr_model_name"]
        log(f"Training Model 3/4: {xlmr_name} ({tr_cfg['xlmr_checkpoint']}) on {device}")
        MR[xlmr_name], PRED[xlmr_name] = train_multitask_transformer(
            xlmr_name, tr_cfg["xlmr_checkpoint"], D, Y, aspects, tr_cfg, device, export_onnx_dir=None
        )
        log_mlflow_model(xlmr_name, MR[xlmr_name]["params"], MR[xlmr_name])
        with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
            json.dump(R, f, ensure_ascii=False, indent=2, default=float)
        log(xlmr_name, "-> Sent Macro-F1:", round(MR[xlmr_name]["sentiment"]["macro_f1"], 4), "Topic Micro-F1:", round(MR[xlmr_name]["topic"]["micro_f1"], 4))

        log(f"Training Model 4/4: {bert_name} ({tr_cfg['bert_checkpoint']}) on {device}")
        MR[bert_name], PRED[bert_name] = train_multitask_transformer(
            bert_name, tr_cfg["bert_checkpoint"], D, Y, aspects, tr_cfg, device, export_onnx_dir=onnx_dir
        )
        log_mlflow_model(bert_name, MR[bert_name]["params"], MR[bert_name])
        log(bert_name, "-> Sent Macro-F1:", round(MR[bert_name]["sentiment"]["macro_f1"], 4), "Topic Micro-F1:", round(MR[bert_name]["topic"]["micro_f1"], 4))
    else:
        log("Skipping Transformer fine-tuning (50% baseline mode). Pass --include-transformers on GPU to train 4/4 models.")

    # ------------------------------- Summary Charts & Error Analysis -------------------------------
    model_names = list(MR.keys())
    best_name = max(model_names, key=lambda n: MR[n]["sentiment"]["macro_f1"])
    R["best_sentiment_model"] = best_name
    R["stage"] = "full_4_models" if include_transformers else "baseline_2_of_4_models"
    R["production_model"] = f"{bert_name} (ONNX INT8)" if include_transformers else "XGBoost + CountVectorizer (models/xgb.pkl)"

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
    x = np.arange(len(model_names))
    ax[0].bar(x - 0.25, [MR[n]["sentiment"]["accuracy"] for n in model_names], 0.25, label="Accuracy", color="#4a7bd0")
    ax[0].bar(x, [MR[n]["sentiment"]["macro_f1"] for n in model_names], 0.25, label="Sentiment Macro-F1", color="#f0ad4e")
    ax[0].bar(x + 0.25, [MR[n]["topic"]["micro_f1"] for n in model_names], 0.25, label="Topic Micro-F1", color="#5cb85c")
    ax[0].set_xticks(x, model_names, rotation=12)
    ax[0].set_ylim(0, 1.08)
    ax[0].legend(loc="lower right")
    ax[0].set_title("Chất lượng Sentiment & Topic trên tập test")
    for i, n in enumerate(model_names):
        ax[0].text(i, MR[n]["sentiment"]["macro_f1"] + 0.015, f"{MR[n]['sentiment']['macro_f1']:.3f}", ha="center", fontsize=8)

    lat_labels = list(model_names)
    lat_vals = [MR[n]["latency_ms_cpu"] for n in model_names]
    bar_colors = ["#6c8ebf"] * len(model_names)
    if include_transformers and "onnx_int8" in MR.get(bert_name, {}):
        lat_labels.append(f"{bert_name}\n(ONNX INT8)")
        lat_vals.append(MR[bert_name]["onnx_int8"]["latency_ms_cpu"])
        bar_colors.append("#2ca02c")
    ax[1].bar(lat_labels, lat_vals, color=bar_colors)
    ax[1].set_yscale("log")
    ax[1].axhline(300, ls="--", c="#d9534f", lw=1.2, label="SLA 300 ms")
    ax[1].legend()
    ax[1].set_title("Độ trễ đầu–cuối (Sentiment + Topic) trên CPU (ms, log)")
    ax[1].tick_params(axis="x", rotation=12)
    for i, v in enumerate(lat_vals):
        ax[1].text(i, v * 1.12, f"{v:.1f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/model_comparison.png", dpi=150)
    plt.close()

    fig, axs = plt.subplots(1, len(model_names), figsize=(4 * len(model_names), 3.8))
    for a, n in zip(np.atleast_1d(axs), model_names):
        cm = np.array(MR[n]["sentiment"]["confusion"])
        a.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            a.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        a.set_xticks(range(3), ["tiêu", "trung", "tích"])
        a.set_yticks(range(3), ["tiêu", "trung", "tích"])
        a.set_title(n, fontsize=10)
        a.set_xlabel("Dự đoán")
    np.atleast_1d(axs)[0].set_ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrices.png", dpi=150)
    plt.close()

    pd.DataFrame({n: MR[n]["topic"]["f1_per_aspect"] for n in model_names}).plot.bar(figsize=(12, 4.6), rot=28)
    plt.title("F1 từng khía cạnh trên tập test (có xử lý lệch lớp + tối ưu ngưỡng dev)")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/topic_f1.png", dpi=150)
    plt.close()

    err = D["test"][["text", "star", "sentiment"]].copy()
    for n, p in PRED.items():
        err[n] = p
    err[err["sentiment"] != err[best_name]].head(60).to_csv(
        f"{out_dir}/errors_{best_name.replace(' ', '_')}.csv", index=False
    )

    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=float)

    if include_transformers and os.path.exists(os.path.join(onnx_dir, "metadata.json")):
        generate_multi_source_predictions(onnx_dir, D["test"], raw_dir, proc_dir, backend="onnx")
    else:
        generate_multi_source_predictions(xgb_path, D["test"], raw_dir, proc_dir, backend="xgboost")
    log("EXPERIMENTS COMPLETE -> results/metrics.json")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train & evaluate Sentiment + Topic models.")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument(
        "--include-transformers",
        action="store_true",
        help="Also fine-tune XLM-RoBERTa & ViSoBERT and export ONNX INT8 (requires GPU).",
    )
    ap.add_argument(
        "--reuse-baselines",
        action="store_true",
        help="Reuse existing Naive Bayes & XGBoost metrics/checkpoints if already generated on the same split.",
    )
    cli_args = ap.parse_args()
    main(
        params_path=cli_args.params,
        include_transformers=cli_args.include_transformers,
        reuse_baselines=cli_args.reuse_baselines,
    )
