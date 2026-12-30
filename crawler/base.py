"""Shared utilities for polite, idempotent multi-source review crawlers.

Enforces privacy (no reviewer PII: no name, avatar, user_id, email, phone)
and idempotent deduplication keyed by (source, review_id).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from datetime import UTC, datetime

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SCHEMA_FIELDS = (
    "review_id",
    "source",
    "product_id",
    "product_name",
    "category",
    "content",
    "rating",
    "created_at",
    "crawled_at",
)


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dotenv_if_present(env_path: str = ".env") -> bool:
    """Load key=value pairs from .env without overriding already-set environment variables.

    Works with or without python-dotenv installed so lightweight CI environments stay safe.
    """
    if not os.path.exists(env_path):
        return False
    loaded = False
    with open(env_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            # Strip inline comments outside quotes and surrounding quotes
            val = val.strip()
            if val and val[0] in ("'", '"') and len(val) >= 2 and val[-1] == val[0]:
                val = val[1:-1]
            else:
                val = val.split("#", 1)[0].strip()
            if key and val and key not in os.environ:
                os.environ[key] = val
                loaded = True
    return loaded


def make_session(user_agent: str = "Mozilla/5.0 (compatible; PTCHTTM-ResearchCrawler/1.0)") -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": user_agent, "Accept": "application/json"})
    return session


def normalize_record(row: dict) -> dict | None:
    """Validate and project a raw review dict onto the canonical privacy-safe schema."""
    content = str(row.get("content") or "").strip()
    if len(content) < 3:
        return None
    rating_raw = row.get("rating")
    try:
        rating = int(round(float(rating_raw))) if rating_raw is not None else None
        if rating is not None and not (1 <= rating <= 5):
            rating = None
    except (ValueError, TypeError):
        rating = None

    return {
        "review_id": str(row.get("review_id") or ""),
        "source": str(row.get("source") or "unknown").lower(),
        "product_id": str(row.get("product_id") or ""),
        "product_name": str(row.get("product_name") or "").strip(),
        "category": str(row.get("category") or "general").strip(),
        "content": content,
        "rating": rating,
        "created_at": str(row.get("created_at") or now_iso()),
        "crawled_at": str(row.get("crawled_at") or now_iso()),
    }


def save_jsonl(records: Iterable[dict], out_path: str) -> dict[str, int]:
    """Idempotently merge and save records to JSONL, deduplicating by (source, review_id) and content."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    existing: list[dict] = []
    seen_ids: set[tuple[str, str]] = set()
    seen_texts: set[tuple[str, str]] = set()

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (str(item.get("source", "")), str(item.get("review_id", "")))
                tkey = (str(item.get("source", "")), str(item.get("content", "")).strip().lower())
                if key[1] and key in seen_ids:
                    continue
                if tkey in seen_texts:
                    continue
                if key[1]:
                    seen_ids.add(key)
                seen_texts.add(tkey)
                existing.append(item)

    added = 0
    skipped = 0
    for raw in records:
        rec = normalize_record(raw)
        if rec is None:
            skipped += 1
            continue
        key = (rec["source"], rec["review_id"])
        tkey = (rec["source"], rec["content"].lower())
        if (key[1] and key in seen_ids) or tkey in seen_texts:
            skipped += 1
            continue
        if key[1]:
            seen_ids.add(key)
        seen_texts.add(tkey)
        existing.append(rec)
        added += 1

    with open(out_path, "w", encoding="utf-8") as f:
        for item in existing:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {"total": len(existing), "added": added, "skipped": skipped}
