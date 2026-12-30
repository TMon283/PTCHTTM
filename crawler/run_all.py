"""Unified automated crawler entrypoint for all 3 required sources (Tiki, Shopee, Google Reviews).

Reads configuration from params.yaml so it integrates directly with DVC (`dvc repro`)
and GitHub Actions scheduled cron (`.github/workflows/crawl.yml`).
"""
from __future__ import annotations

import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crawler.base import load_dotenv_if_present, now_iso
from crawler.google_reviews import run_google_crawler
from crawler.shopee_reviews import run_shopee_crawler
from crawler.tiki_reviews import run_tiki_crawler


def main(params_path: str = "params.yaml") -> None:
    load_dotenv_if_present()
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    crawl_cfg = cfg.get("crawl", {})
    raw_dir = cfg.get("data", {}).get("raw_dir", "data/raw")
    os.makedirs(raw_dir, exist_ok=True)

    summary = {"ran_at": now_iso(), "sources": {}}

    tiki_out = os.path.join(raw_dir, "tiki.jsonl")
    summary["sources"]["tiki"] = run_tiki_crawler(
        out_path=tiki_out,
        category_id=int(crawl_cfg.get("tiki_category_id", 1789)),
        category_ids=crawl_cfg.get("tiki_category_ids"),
        max_products=int(crawl_cfg.get("tiki_max_products", 16)),
        max_pages=int(crawl_cfg.get("tiki_max_pages", 5)),
        max_items=int(crawl_cfg.get("tiki_max_items", 500)),
        delay=float(crawl_cfg.get("tiki_delay_sec", 0.6)),
    )

    shopee_out = os.path.join(raw_dir, "shopee.jsonl")
    summary["sources"]["shopee"] = run_shopee_crawler(
        out_path=shopee_out,
        max_items=int(crawl_cfg.get("shopee_max_items", 500)),
        targets=crawl_cfg.get("shopee_targets"),
    )

    google_out = os.path.join(raw_dir, "google.jsonl")
    summary["sources"]["google"] = run_google_crawler(
        out_path=google_out,
        place_ids=crawl_cfg.get("google_place_ids"),
        place_queries=crawl_cfg.get("google_place_queries"),
        max_items=int(crawl_cfg.get("google_max_items", 500)),
    )

    summary_path = os.path.join(raw_dir, "crawl_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
