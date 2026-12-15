"""
Green (green-japan.com) job listing scraper
============================================================
Personal/educational research use only. Green's robots.txt allows
crawling these listing paths (and publishes a jobs sitemap), but its
Terms of Service (Article 11) prohibit reproducing/publishing scraped
content beyond personal use -- so this data must stay local, used only
for training a personal ML model, never republished or redistributed.

Each category below is one of Green's own search buckets (a "job tag"
or a static "keyword" SEO page). Green has no single tag that separates
"AI engineer" from "machine learning engineer", so both are scraped
under the combined ai_ml_engineer bucket; the final 7-way label split
happens later in model/clean_merge.py using title/skill text rules.

Usage:
    python green_scraper.py [--max-pages N]

Notes:
    - Rate-limited to one request every ~2-3s.
    - Checkpoint files (data/raw/green_<category>.ckpt.json) let a run
      resume after a crash instead of re-fetching pages.
    - Output: one JSON-lines file per category in data/raw/.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import requests

BASE = "https://www.green-japan.com"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}

PAGE_SIZE = 20
MIN_DELAY, MAX_DELAY = 2.0, 3.5

CATEGORIES = {
    "data_analyst": {"mode": "tag", "id": 38, "label_ja": "データアナリスト"},
    "data_scientist": {"mode": "tag", "id": 62, "label_ja": "データサイエンティスト"},
    "ai_ml_engineer": {"mode": "tag", "id": 61, "label_ja": "AI・機械学習エンジニア"},
    "it_consultant": {"mode": "tag", "id": 64, "label_ja": "ITコンサルタント・プリセールス"},
    "infra_engineer": {"mode": "keyword", "id": 3, "label_ja": "インフラエンジニア"},
    "systems_engineer": {"mode": "keyword", "id": 6, "label_ja": "汎用系システムエンジニア"},
}

NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S
)


def build_url(category: dict, page: int) -> str:
    path = "job_tag_l" if category["mode"] == "tag" else "keyword"
    url = f"{BASE}/jobs/{path}/{category['id']}"
    return url if page == 1 else f"{url}?page={page}"


def fetch_page(url: str) -> dict | None:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    m = NEXT_DATA_RE.search(resp.text)
    if not m:
        return None
    return json.loads(m.group(1))


def extract_offers(next_data: dict, category_key: str, page: int) -> list[dict]:
    pp = next_data.get("props", {}).get("pageProps", {})
    offers = pp.get("defaultSearchJobOfferData", {}).get("jobOffers", [])
    rows = []
    for o in offers:
        rows.append({
            "id": o.get("id"),
            "source_category": category_key,
            "page": page,
            "role_label": o.get("name"),
            "posting_title": o.get("title"),
            "salary_text": o.get("salary"),
            "area_name": o.get("areaName"),
            "skill_names": o.get("skillNames", []),
            "tag_names": o.get("tagNames", []),
            "company_name": (o.get("company") or {}).get("name"),
            "employees_number": o.get("employeesNumber"),
            "established_year": o.get("establishedYear"),
            "job_offer_url": o.get("jobOfferUrl"),
            "updated_at_ts": o.get("jobOfferUpdatedAtTimestamp"),
        })
    return rows


def total_count(next_data: dict) -> int:
    pp = next_data.get("props", {}).get("pageProps", {})
    return pp.get("defaultSearchJobOfferData", {}).get("totalJobOfferCount", 0)


def load_checkpoint(category_key: str) -> dict:
    ckpt_path = RAW_DIR / f"green_{category_key}.ckpt.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text())
    return {"last_page": 0, "seen_ids": []}


def save_checkpoint(category_key: str, ckpt: dict) -> None:
    ckpt_path = RAW_DIR / f"green_{category_key}.ckpt.json"
    ckpt_path.write_text(json.dumps(ckpt))


def scrape_category(category_key: str, category: dict, max_pages: int) -> None:
    ckpt = load_checkpoint(category_key)
    seen_ids = set(ckpt["seen_ids"])
    start_page = ckpt["last_page"] + 1
    out_path = RAW_DIR / f"green_{category_key}.jsonl"

    first_url = build_url(category, 1)
    first_data = fetch_page(first_url)
    time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
    if first_data is None:
        print(f"[{category_key}] could not load first page, skipping")
        return

    total = total_count(first_data)
    total_pages = min(max_pages, -(-total // PAGE_SIZE))
    print(f"[{category_key}] total listed: {total}, scraping up to page {total_pages}")

    with out_path.open("a", encoding="utf-8") as f:
        for page in range(start_page, total_pages + 1):
            if page == 1:
                data = first_data
            else:
                url = build_url(category, page)
                try:
                    data = fetch_page(url)
                except requests.RequestException as e:
                    print(f"[{category_key}] page {page} failed: {e}")
                    break
                time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
            if data is None:
                break

            rows = extract_offers(data, category_key, page)
            new_rows = [r for r in rows if r["id"] not in seen_ids]
            for r in new_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                seen_ids.add(r["id"])

            print(f"[{category_key}] page {page}: +{len(new_rows)} new ({len(rows)} total on page)")
            ckpt["last_page"] = page
            ckpt["seen_ids"] = list(seen_ids)
            save_checkpoint(category_key, ckpt)

            if not rows:
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=25,
                         help="cap pages per category (20 listings/page)")
    parser.add_argument("--category", choices=list(CATEGORIES), default=None,
                         help="scrape only this category")
    args = parser.parse_args()

    targets = {args.category: CATEGORIES[args.category]} if args.category else CATEGORIES
    for key, cat in targets.items():
        scrape_category(key, cat, args.max_pages)


if __name__ == "__main__":
    main()
