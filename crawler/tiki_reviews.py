"""Live public review crawler for Tiki (tiki.vn/api/v2/reviews).

Polite rate limiting, automatic retries, PII removal, and idempotent JSONL deduplication.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from datetime import UTC, datetime

from crawler.base import make_session, now_iso, save_jsonl

LISTINGS_API = "https://tiki.vn/api/personalish/v1/blocks/listings"
REVIEWS_API = "https://tiki.vn/api/v2/reviews"


def discover_products(category_id: int = 1789, limit: int = 10) -> list[dict]:
    """Discover popular products with reviews in a Tiki category (default 1789: Smartphones/Tablets)."""
    session = make_session()
    try:
        r = session.get(
            LISTINGS_API,
            params={"limit": max(limit * 3, 20), "category": category_id, "sort": "top_seller"},
            timeout=15,
        )
        r.raise_for_status()
        items = r.json().get("data", [])
    except Exception:
        items = []

    products = [
        {"id": str(it["id"]), "name": str(it.get("name", f"Tiki Product {it['id']}"))}
        for it in items
        if it.get("id") and int(it.get("review_count", 0) or 0) > 0
    ]
    if not products:
        # Fallback: also query general accessories/electronics categories if top_seller has few reviews
        for fallback_cat in (1815, 1846, 1789):
            try:
                r = session.get(
                    LISTINGS_API,
                    params={"limit": 30, "category": fallback_cat, "sort": "review_count"},
                    timeout=15,
                )
                if r.status_code == 200:
                    for it in r.json().get("data", []):
                        if it.get("id") and int(it.get("review_count", 0) or 0) > 0:
                            products.append({"id": str(it["id"]), "name": str(it.get("name", ""))})
            except Exception:
                continue
            if len(products) >= limit:
                break
    return products[:limit]


def fetch_product_reviews(
    product_id: str,
    product_name: str = "",
    category: str = "electronics",
    max_pages: int = 5,
    delay: float = 0.6,
) -> Iterator[dict]:
    """Yield privacy-safe public reviews for one Tiki product."""
    session = make_session()
    crawled_at = now_iso()
    for page in range(1, max_pages + 1):
        try:
            r = session.get(
                REVIEWS_API,
                params={"product_id": product_id, "page": page, "limit": 20, "sort": "score|desc"},
                timeout=15,
            )
            if r.status_code != 200:
                break
            data = r.json().get("data", [])
        except Exception:
            break

        if not data:
            break

        for it in data:
            content = str(it.get("content") or "").strip()
            if not content:
                title = str(it.get("title") or "").strip()
                content = title
            if not content:
                continue
            ts = it.get("created_at")
            if isinstance(ts, (int, float)) and ts > 0:
                created_iso = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                created_iso = crawled_at
            yield {
                "review_id": f"tiki_{it.get('id')}",
                "source": "tiki",
                "product_id": str(product_id),
                "product_name": product_name or f"Tiki #{product_id}",
                "category": category,
                "content": content,
                "rating": it.get("rating"),
                "created_at": created_iso,
                "crawled_at": crawled_at,
            }
        time.sleep(delay)


def run_tiki_crawler(
    out_path: str = "data/raw/tiki.jsonl",
    product_ids: list[str] | None = None,
    category_id: int = 1789,
    max_products: int = 8,
    max_pages: int = 5,
    delay: float = 0.6,
) -> dict[str, int]:
    """Run Tiki crawler end-to-end and persist deduplicated JSONL."""
    if product_ids:
        products = [{"id": str(pid), "name": f"Tiki Product {pid}"} for pid in product_ids]
    else:
        products = discover_products(category_id=category_id, limit=max_products)

    records: list[dict] = []
    for prod in products:
        for row in fetch_product_reviews(
            product_id=prod["id"],
            product_name=prod["name"],
            max_pages=max_pages,
            delay=delay,
        ):
            records.append(row)

    stats = save_jsonl(records, out_path)
    stats["products_scanned"] = len(products)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crawl public Tiki product reviews.")
    ap.add_argument("--product-ids", nargs="*", default=None)
    ap.add_argument("--category-id", type=int, default=1789)
    ap.add_argument("--max-products", type=int, default=8)
    ap.add_argument("--max-pages", type=int, default=5)
    ap.add_argument("--delay", type=float, default=0.6)
    ap.add_argument("--out", default="data/raw/tiki.jsonl")
    args = ap.parse_args()
    res = run_tiki_crawler(
        out_path=args.out,
        product_ids=args.product_ids or None,
        category_id=args.category_id,
        max_products=args.max_products,
        max_pages=args.max_pages,
        delay=args.delay,
    )
    print(f"[Tiki] {res}")
