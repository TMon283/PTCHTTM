"""Unit tests for upgraded multi-source crawlers, Label Studio kit, and Cohen's kappa pipeline.

Owned by Trần Anh Quốc (B24DTCN153 — Data & Crawlers, Group 13).
"""
from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET

from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crawler.base import load_dotenv_if_present
from crawler.google_reviews import _extract_place_reviews, search_google_places_live
from crawler.shopee_reviews import fetch_shopee_live, infer_shopee_category
from src.gold_evaluation import (
    ASPECTS,
    compute_cohens_kappa,
    export_label_studio_tasks,
    interpret_kappa,
)


def test_load_dotenv_does_not_override_existing_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\nGOOGLE_PLACES_API_KEY=from_file_key # inline comment\nEXISTING_KEY='from_file'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GOOGLE_PLACES_API_KEY", raising=False)
    monkeypatch.setenv("EXISTING_KEY", "from_shell")

    assert load_dotenv_if_present(str(env_file)) is True
    assert os.environ["GOOGLE_PLACES_API_KEY"] == "from_file_key"
    assert os.environ["EXISTING_KEY"] == "from_shell"


def test_shopee_category_inference_and_polite_abort(monkeypatch):
    assert infer_shopee_category("Áo thun vải mềm, mặc đúng form size M")[0] == "fashion"
    assert infer_shopee_category("Kem chống nắng dưỡng da mùi thơm dịu")[0] == "cosmetics"
    assert infer_shopee_category("Tai nghe bluetooth pin trâu sạc nhanh")[0] == "electronics"
    assert infer_shopee_category("Nồi inox gia dụng bếp đẹp chắc chắn")[0] == "home_appliance"

    class _BlockedResp:
        status_code = 403

        def json(self):
            return {"error": 90309999}

    class _FakeSession:
        def get(self, *_args, **_kwargs):
            return _BlockedResp()

    monkeypatch.setattr("crawler.shopee_reviews.make_session", lambda: _FakeSession())
    assert fetch_shopee_live("123", "456", limit=20, delay=0.0) == []


def test_google_places_extract_and_search_text(monkeypatch):
    payload = {
        "id": "ChIJ_TEST_VN",
        "displayName": {"text": "Thế Giới Di Động Cầu Giấy"},
        "primaryType": "electronics_store",
        "reviews": [
            {
                "rating": 5,
                "text": {"text": "Nhân viên tư vấn rất nhiệt tình, giá hợp lý"},
                "publishTime": "2026-12-01T10:00:00Z",
            }
        ],
    }
    recs = _extract_place_reviews(payload, "fallback", "2026-12-30T00:00:00Z")
    assert len(recs) == 1
    assert recs[0]["source"] == "google"
    assert recs[0]["product_name"] == "Thế Giới Di Động Cầu Giấy"
    assert recs[0]["rating"] == 5

    class _OkResp:
        status_code = 200

        def json(self):
            return {"places": [payload]}

    class _FakeSession:
        def post(self, *_args, **_kwargs):
            return _OkResp()

    monkeypatch.setattr("crawler.google_reviews.make_session", lambda: _FakeSession())
    out = search_google_places_live(["Thế Giới Di Động Cầu Giấy"], api_key="fake-key")
    assert len(out) == 1 and out[0]["product_id"] == "ChIJ_TEST_VN"


def test_label_studio_xml_config_valid_and_complete():
    cfg_path = "configs/label_studio_config.xml"
    assert os.path.exists(cfg_path)
    root = ET.parse(cfg_path).getroot()
    sent_choices = [c.attrib["value"] for c in root.findall(".//Choices[@name='sentiment']/Choice")]
    aspect_choices = [c.attrib["value"] for c in root.findall(".//Choices[@name='aspects']/Choice")]
    assert sent_choices == ["tiêu cực", "trung tính", "tích cực"]
    assert set(aspect_choices) == set(ASPECTS)


def test_gold_export_and_cohens_kappa_exact(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for src in ("tiki", "shopee", "google"):
        rows = [
            {
                "review_id": f"{src}_{i}",
                "source": src,
                "category": "general",
                "product_name": f"Prod {i}",
                "rating": (i % 5) + 1,
                "content": f"Đánh giá số {i} rất chi tiết từ nguồn {src}",
                "created_at": "2026-12-01T00:00:00Z",
            }
            for i in range(6)
        ]
        with open(raw_dir / f"{src}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    gold_dir = tmp_path / "gold"
    exp = export_label_studio_tasks(str(raw_dir), str(gold_dir), per_source=3, seed=42)
    assert exp["total_tasks"] == 9
    assert exp["by_source"] == {"tiki": 3, "shopee": 3, "google": 3}

    # Build dual-annotator fixture (1 disagreement out of 6 -> exact sklearn kappa check)
    pairs = [
        ("tiêu cực", "tiêu cực"),
        ("tiêu cực", "tiêu cực"),
        ("trung tính", "trung tính"),
        ("trung tính", "tích cực"),
        ("tích cực", "tích cực"),
        ("tích cực", "tích cực"),
    ]
    tasks = []
    for idx, (s1, s2) in enumerate(pairs, 1):
        tasks.append(
            {
                "id": idx,
                "data": {"review_id": f"r{idx}", "source": "tiki", "category": "electronics", "rating": 5, "text": f"Mẫu {idx}"},
                "annotations": [
                    {
                        "id": idx * 10 + 1,
                        "completed_by": "A1",
                        "result": [
                            {"from_name": "sentiment", "value": {"choices": [s1]}},
                            {"from_name": "aspects", "value": {"choices": ["GENERAL"]}},
                        ],
                    },
                    {
                        "id": idx * 10 + 2,
                        "completed_by": "A2",
                        "result": [
                            {"from_name": "sentiment", "value": {"choices": [s2]}},
                            {"from_name": "aspects", "value": {"choices": ["GENERAL"]}},
                        ],
                    },
                ],
                "consensus": {"sentiment": s1, "aspects": ["GENERAL"]},
            }
        )
    ann_path = gold_dir / "ann.json"
    ann_path.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")

    res = compute_cohens_kappa(
        str(ann_path),
        str(gold_dir / "gold.csv"),
        str(gold_dir / "gold.json"),
        str(gold_dir / "kappa.json"),
    )
    expected_k = round(float(cohen_kappa_score([p[0] for p in pairs], [p[1] for p in pairs])), 4)
    assert res["sentiment"]["cohens_kappa"] == expected_k
    assert res["sentiment"]["n_disagreements"] == 1
    assert "Substantial" in interpret_kappa(0.75) or "Almost Perfect" in interpret_kappa(0.85)
