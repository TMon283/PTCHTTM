"""Locust load testing suite for Inference API (/health, /stats, /predict, /batch-predict).

Author/Owner: Vũ Thu Trang (B24DTCN172) — QA, Load Testing & Monitoring.

Usage (20-50 concurrent users, headless):
    locust -f locustfile.py --host http://localhost:8000 --headless -u 30 -r 5 -t 30s

Optional structured JSON summary export for reports:
    LOCUST_SUMMARY_JSON=results/locust_summary.json locust -f locustfile.py \
        --host http://localhost:8000 --headless -u 30 -r 5 -t 30s
"""
from __future__ import annotations

import json
import os
import random
from datetime import UTC, datetime

from locust import HttpUser, between, events, task

SAMPLE_REVIEWS = [
    "Máy đẹp, pin trâu nhưng giao hàng hơi chậm",
    "Pin tụt nhanh quá, chơi game hay bị lag và nóng máy",
    "Camera chụp nét, nhân viên tư vấn rất nhiệt tình",
    "Sản phẩm tạm ổn trong tầm giá, đóng gói cẩn thận",
    "Sp ko đc tốt như quảng cáo, hơi thất vọng 😡",
    "Giao hàng nhanh, hàng nguyên seal chính hãng, rất hài lòng 😍",
    "Màn hình sáng đẹp nhưng bộ nhớ 64GB hơi ít để lưu ảnh",
    "Giá hơi cao so với cấu hình, được cái thiết kế sang trọng",
    "Quán cà phê sạch sẽ, đồ uống ngon, nhân viên phục vụ chu đáo",
    "Áo vải mát, đúng form nhưng đường may có vài chỗ chỉ thừa",
]


@events.quitting.add_listener
def _export_summary_on_quit(environment, **_kwargs):
    """Persist p50/p95/p99, RPS and failure rate to JSON when LOCUST_SUMMARY_JSON is set."""
    out_path = os.environ.get("LOCUST_SUMMARY_JSON", "").strip()
    if not out_path:
        return

    stats = environment.stats
    total = stats.total
    endpoints = {}
    for (name, method), entry in stats.entries.items():
        endpoints[f"{method} {name}"] = {
            "num_requests": int(entry.num_requests),
            "num_failures": int(entry.num_failures),
            "fail_ratio": round(float(entry.fail_ratio), 4),
            "avg_ms": round(float(entry.avg_response_time), 2),
            "min_ms": round(float(entry.min_response_time or 0.0), 2),
            "p50_ms": round(float(entry.get_response_time_percentile(0.50)), 2),
            "p95_ms": round(float(entry.get_response_time_percentile(0.95)), 2),
            "p99_ms": round(float(entry.get_response_time_percentile(0.99)), 2),
            "max_ms": round(float(entry.max_response_time or 0.0), 2),
            "rps": round(float(entry.total_rps), 2),
        }

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "host": str(environment.host or ""),
        "target_users": int(getattr(environment.parsed_options, "num_users", 0) or 0),
        "spawn_rate": float(getattr(environment.parsed_options, "spawn_rate", 0) or 0),
        "total": {
            "num_requests": int(total.num_requests),
            "num_failures": int(total.num_failures),
            "fail_ratio": round(float(total.fail_ratio), 4),
            "avg_ms": round(float(total.avg_response_time), 2),
            "p50_ms": round(float(total.get_response_time_percentile(0.50)), 2),
            "p95_ms": round(float(total.get_response_time_percentile(0.95)), 2),
            "p99_ms": round(float(total.get_response_time_percentile(0.99)), 2),
            "max_ms": round(float(total.max_response_time or 0.0), 2),
            "rps": round(float(total.total_rps), 2),
        },
        "endpoints": endpoints,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


class ReviewApiUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(1)
    def check_health(self):
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code != 200 or resp.json().get("status") != "ok":
                resp.failure(f"Unhealthy response: {resp.status_code}")

    @task(1)
    def check_stats(self):
        self.client.get("/stats")

    @task(6)
    def predict_single(self):
        payload = {
            "text": random.choice(SAMPLE_REVIEWS),
            "source": random.choice(["tiki", "shopee", "google", "locust"]),
            "product_name": "Sản phẩm kiểm thử tải",
        }
        with self.client.post("/predict", json=payload, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif "sentiment" not in resp.json():
                resp.failure("Missing sentiment key")

    @task(2)
    def predict_batch(self):
        batch = random.sample(SAMPLE_REVIEWS, 5)
        with self.client.post(
            "/batch-predict",
            json={"texts": batch, "source": "locust_batch"},
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif resp.json().get("count") != len(batch):
                resp.failure("Batch count mismatch")
