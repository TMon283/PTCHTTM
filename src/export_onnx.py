"""Multi-task Transformer model definition & ONNX + INT8 dynamic quantization exporter.

Shares ONE pretrained encoder (e.g., uitnlp/visobert or FacebookAI/xlm-roberta-base)
across BOTH Sentiment (3 classes) and Topic/Aspect (10 multi-label) heads so production
serving performs a single forward pass with half the memory and latency.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


class MultiTaskReviewClassifier(nn.Module):
    """Shared Transformer encoder with dual heads: 3-class sentiment + multi-label aspects."""

    def __init__(self, checkpoint: str, num_sent: int = 3, num_topics: int = 10, dropout: float = 0.15):
        super().__init__()
        self.config = AutoConfig.from_pretrained(checkpoint)
        self.encoder = AutoModel.from_pretrained(checkpoint, config=self.config)
        hidden = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.sent_head = nn.Linear(hidden, num_sent)
        self.topic_head = nn.Linear(hidden, num_topics)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling with attention mask gives stable representations across BERT/RoBERTa variants
        token_emb = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(token_emb)
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.dropout(pooled)
        return self.sent_head(feat), self.topic_head(feat)


def export_multitask_to_onnx(
    model: MultiTaskReviewClassifier,
    tokenizer: AutoTokenizer,
    out_dir: str,
    *,
    aspects: Sequence[str],
    sent_labels: Sequence[str],
    topic_thresholds: Sequence[float],
    max_len: int = 128,
    preprocess_mode: str = "norm",
    model_name: str = "ViSoBERT",
    checkpoint: str = "uitnlp/visobert",
    quantize_int8: bool = True,
) -> dict:
    """Export MultiTaskReviewClassifier to ONNX (FP32) and optionally INT8 quantized ONNX."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(out_dir, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    tokenizer.save_pretrained(out_dir)

    sample = tokenizer(
        ["Pin trâu, camera chụp đẹp nhưng giao hàng hơi chậm"],
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )
    tmp_dir = os.environ.get("CKPT_TMP_DIR") or out_dir
    os.makedirs(tmp_dir, exist_ok=True)
    fp32_path = os.path.join(tmp_dir if quantize_int8 else out_dir, "model_fp32.onnx")
    int8_path = os.path.join(out_dir, "model_int8.onnx")

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (sample["input_ids"], sample["attention_mask"]),
            fp32_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["sent_logits", "topic_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "sent_logits": {0: "batch"},
                "topic_logits": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    active_file = "model_fp32.onnx"
    if quantize_int8:
        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        active_file = "model_int8.onnx"
        # Remove heavy FP32 copy to keep artifact lightweight for Docker / Serverless
        if os.path.exists(int8_path) and os.path.getsize(int8_path) > 0:
            os.remove(fp32_path)
            data_file = fp32_path + ".data"
            if os.path.exists(data_file):
                os.remove(data_file)

    active_path = os.path.join(out_dir, active_file)

    # Verify ONNX parity vs PyTorch
    with torch.no_grad():
        pt_s, pt_t = model_cpu(sample["input_ids"], sample["attention_mask"])
    sess = ort.InferenceSession(active_path, providers=["CPUExecutionProvider"])
    ort_s, ort_t = sess.run(
        None,
        {
            "input_ids": sample["input_ids"].numpy().astype(np.int64),
            "attention_mask": sample["attention_mask"].numpy().astype(np.int64),
        },
    )
    same_sent = bool(int(pt_s.argmax(-1).item()) == int(np.argmax(ort_s, axis=-1)[0]))
    max_diff = float(np.max(np.abs(pt_s.numpy() - ort_s)))

    meta = {
        "model_name": model_name,
        "checkpoint": checkpoint,
        "onnx_file": active_file,
        "quantized_int8": quantize_int8,
        "aspects": list(aspects),
        "sent_labels": list(sent_labels),
        "topic_thresholds": [round(float(x), 4) for x in topic_thresholds],
        "max_len": int(max_len),
        "preprocess_mode": preprocess_mode,
        "model_version": f"{model_name.lower()}-onnx-{'int8' if quantize_int8 else 'fp32'}-v1",
        "size_mb": round(os.path.getsize(active_path) / 1e6, 2),
        "parity_same_arg": same_sent,
        "parity_max_logit_diff": round(max_diff, 4),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def benchmark_onnx_cpu(
    out_dir: str,
    texts: Sequence[str],
    preprocess_fn,
    n: int = 150,
    num_threads: int = 4,
) -> float:
    """Measure end-to-end CPU latency (preprocess + tokenize + ONNX Sentiment&Topic) in ms/review."""
    import onnxruntime as ort

    with open(os.path.join(out_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(out_dir)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        os.path.join(out_dir, meta["onnx_file"]),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    max_len = int(meta["max_len"])
    sample_texts = list(texts)[:n]

    def run_one(raw_text: str):
        clean = preprocess_fn(raw_text)
        enc = tokenizer(
            [clean],
            truncation=True,
            max_length=max_len,
            padding=False,
            return_tensors="np",
        )
        return sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )

    # Warm-up
    run_one(sample_texts[0])
    t0 = time.perf_counter()
    for x in sample_texts:
        run_one(x)
    return (time.perf_counter() - t0) / len(sample_texts) * 1000.0
