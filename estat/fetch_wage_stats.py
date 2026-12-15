"""
e-Stat wage benchmark fetcher
============================================================
Pulls the government Basic Survey on Wage Structure (賃金構造基本統計調査)
occupation-level wage table as an official ground-truth benchmark, used to
sanity-check the salary ranges scraped from Green job postings.

100% public data, no ToS concerns -- this is the one data source in the
pipeline that's safe to republish freely.

Uses e-Stat's direct file-download endpoint, which needs no API key /
no account (unlike the getStatsData REST API, which requires a free
appId). The table is "（職種）第１表 職種（小分類）別きまって支給する現金給与額、
所定内給与額及び年間賞与その他特別給与額（産業計）" -- occupation-level wages,
all industries, all company sizes combined.

Caveat: Japan's official occupational classification predates most
modern tech job titles, so only 3 of our 7 target categories have a
direct match here (システムコンサルタント・設計者 -> it_consultant,
ソフトウェア作成者 -> systems_engineer, その他の情報処理・通信技術者 ->
infra_engineer). There's no government category for data analyst/data
scientist/ML engineer/AI engineer -- those just aren't part of the
standard classification yet.

e-Stat republishes this table under a new stat_infid most years; check
https://www.e-stat.go.jp/stat-search/files?toukei=00450091&tstat=000001011429
for the current year's id if STAT_INFID below starts 404ing.

Usage:
    python fetch_wage_stats.py
"""

from pathlib import Path

import pandas as pd
import requests

STAT_INFID = "000040421116"  # 令和7年 (2025) survey, 職種（小分類）第１表
DOWNLOAD_URL = f"https://www.e-stat.go.jp/stat-search/file-download?statInfId={STAT_INFID}&fileKind=4"

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = RAW_DIR / "estat_wage_by_occupation.csv"

# column indices in the 企業規模計（10人以上）block, all industries combined
COL_JOB_NAME = 1
COL_MONTHLY_CASH_WAGE = 7   # きまって支給する現金給与額 (千円/month)
COL_ANNUAL_BONUS = 9        # 年間賞与その他特別給与額 (千円/year)
COL_WORKER_COUNT = 10       # 労働者数 (十人)

CATEGORY_MAP = {
    "システムコンサルタント・設計者": "it_consultant",
    "ソフトウェア作成者": "systems_engineer",
    "その他の情報処理・通信技術者": "infra_engineer",
}


def fetch():
    resp = requests.get(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    xlsx_path = RAW_DIR / "estat_wage_by_occupation_raw.xlsx"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    xlsx_path.write_bytes(resp.content)

    df = pd.read_excel(xlsx_path, sheet_name=0, header=None)

    rows = []
    for _, r in df.iterrows():
        name = r[COL_JOB_NAME]
        if not isinstance(name, str):
            continue
        name = name.replace("　", "").replace("\n", "").replace("男女計", "").strip()
        if not name or name == "不詳":
            continue
        monthly_wage = pd.to_numeric(r[COL_MONTHLY_CASH_WAGE], errors="coerce")
        bonus = pd.to_numeric(r[COL_ANNUAL_BONUS], errors="coerce")
        workers = pd.to_numeric(r[COL_WORKER_COUNT], errors="coerce")
        if pd.isna(monthly_wage) or pd.isna(bonus):
            continue
        annual_salary_jpy = (monthly_wage * 12 + bonus) * 1000
        rows.append({
            "job_name_ja": name,
            "category": CATEGORY_MAP.get(name),
            "monthly_cash_wage_jpy": monthly_wage * 1000,
            "annual_bonus_jpy": bonus * 1000,
            "estimated_annual_salary_jpy": annual_salary_jpy,
            "worker_count_tens": workers,
        })

    out = pd.DataFrame(rows)
    # The sheet repeats the full occupation list 3x (男女計/男/女 gender
    # splits back to back, ~145 rows apart) with no reliable per-block
    # marker after the first row -- keep first occurrence per occupation,
    # which is always the 男女計 (combined) figure.
    out = out.drop_duplicates(subset="job_name_ja", keep="first")
    out.to_csv(OUT_PATH, index=False)
    print(f"wrote {len(out)} occupation rows to {OUT_PATH}")
    matched = out[out["category"].notna()]
    print(f"\n{len(matched)} rows matched to our target categories:")
    print(matched[["job_name_ja", "category", "estimated_annual_salary_jpy"]].to_string(index=False))


if __name__ == "__main__":
    fetch()
