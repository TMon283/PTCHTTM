"""Locust load testing scaffold for Inference API (/health, /predict, /batch-predict).

Usage:
    locust -f locustfile.py --host http://localhost:8000 --headless -u 10 -r 2 -t 30s

TODO (Vũ Thu Trang - Thành viên phụ trách Kiểm thử):
  - Chạy kịch bản tải 20–50 concurrent users sau khi triển khai Docker/Render
  - Ghi nhận độ trễ p50/p95 và RPS thực tế vào mục 3.5 Báo cáo dự án
"""
from __future__ import annotations

import random

from locust import HttpUser, between, task

SAMPLE_REVIEWS = [
    "Máy đẹp, pin trâu nhưng giao hàng hơi chậm",
    "Pin tụt nhanh quá, chơi game hay bị lag",
    "Camera chụp nét, nhân viên tư vấn rất nhiệt tình",
    "Sản phẩm tạm ổn trong tầm giá, đóng gói cẩn thận",
    "Sp ko đc tốt như quảng cáo, hơi thất vọng",
]


class ReviewApiUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(1)
    def check_health(self):
        self.client.get("/health")

    @task(5)
    def predict_single(self):
        self.client.post("/predict", json={"text": random.choice(SAMPLE_REVIEWS), "source": "locust"})

    @task(1)
    def predict_batch(self):
        self.client.post(
            "/batch-predict",
            json={"texts": random.sample(SAMPLE_REVIEWS, 3), "source": "locust_batch"},
        )
