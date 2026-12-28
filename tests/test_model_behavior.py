"""Model artifact consistency & CheckList behavioral tests (CLO1 — Trần Ngọc Linh B24DTCN129)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.main import ModelRuntime

ONNX_DIR = "models/visobert_onnx"


@pytest.mark.skipif(
    not ModelRuntime.has_valid_onnx(ONNX_DIR),
    reason="ONNX weight file not present locally (run `python src/run_experiments.py --include-transformers` or `dvc pull`)",
)
def test_visobert_onnx_metadata_and_behavior():
    with open(os.path.join(ONNX_DIR, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["quantized_int8"] is True
    assert len(meta["aspects"]) == 10
    assert len(meta["topic_thresholds"]) == 10
    assert meta["parity_same_arg"] is True
    assert meta["latency_ms_cpu"] < 300.0

    rt = ModelRuntime()
    rt._load_onnx(ONNX_DIR)
    out = rt.predict(
        [
            "Pin trâu, camera chụp rất nét, máy dùng mượt lắm",
            "Máy hay bị đơ giật lag, pin tụt cực nhanh, quá thất vọng",
        ]
    )
    assert out[0]["sentiment"] == "tích cực"
    assert "BATTERY" in out[0]["aspects"] and "CAMERA" in out[0]["aspects"]
    assert out[1]["sentiment"] == "tiêu cực"
    assert "BATTERY" in out[1]["aspects"]
