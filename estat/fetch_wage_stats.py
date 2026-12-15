"""
e-Stat wage benchmark fetcher
============================================================
Pulls the government Basic Survey on Wage Structure (賃金構造基本統計調査)
job-type salary table as an official ground-truth benchmark, used to
sanity-check the salary ranges scraped from Green job postings.

100% public data, no ToS concerns -- this is the one data source in the
pipeline you can freely republish.

Requires a free e-Stat app ID (no credit card):
https://www.e-stat.go.jp/mypage/user/preregister

Set ESTAT_APP_ID and ESTAT_STATS_DATA_ID in .env (see .env.example for
where to find/verify the table id -- e-Stat republishes this table under
a new id most years).

Usage:
    python fetch_wage_stats.py
"""

import csv
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

APP_ID = os.environ.get("ESTAT_APP_ID")
STATS_DATA_ID = os.environ.get("ESTAT_STATS_DATA_ID", "0003030670")
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "estat_wage_by_occupation.csv"

API_URL = "https://api.e-stat.go.jp/rest/3.0/app/json/getStatsData"


def fetch():
    if not APP_ID or APP_ID == "your_free_estat_app_id_here":
        raise SystemExit(
            "ESTAT_APP_ID not set. Get a free app ID (no credit card) at "
            "https://www.e-stat.go.jp/mypage/user/preregister and put it in .env"
        )

    params = {
        "appId": APP_ID,
        "statsDataId": STATS_DATA_ID,
        "metaGetFlg": "Y",
        "cntGetFlg": "N",
    }
    resp = requests.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    result = payload.get("GET_STATS_DATA", {}).get("RESULT", {})
    if result.get("status") != 0:
        raise SystemExit(f"e-Stat API error: {result.get('errorMsg')}")

    data = payload["GET_STATS_DATA"]["STATISTICAL_DATA"]
    class_objs = data["CLASS_INF"]["CLASS_OBJ"]
    code_maps = {}
    for obj in class_objs:
        classes = obj["CLASS"]
        if isinstance(classes, dict):
            classes = [classes]
        code_maps[obj["@id"]] = {c["@code"]: c["@name"] for c in classes}

    values = data["DATA_INF"]["VALUE"]
    if isinstance(values, dict):
        values = [values]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [k for k in values[0].keys() if k != "$"] + ["value"]
        writer.writerow(header)
        for v in values:
            row = []
            for k, val in v.items():
                if k == "$":
                    continue
                row.append(code_maps.get(k, {}).get(val, val))
            row.append(v.get("$"))
            writer.writerow(row)

    print(f"wrote {len(values)} rows to {OUT_PATH}")


if __name__ == "__main__":
    fetch()
