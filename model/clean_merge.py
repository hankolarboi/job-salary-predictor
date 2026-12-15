"""
Clean + merge scraped and bootstrap data into one training table.
============================================================
Combines:
  - data/raw/green_*.jsonl       (scraped from Green, personal use only)
  - data/raw/kaggle_salaries.csv (optional bootstrap dataset, see README)

Output: data/processed/jobs_merged.csv with columns:
  title, category, salary_min_jpy, salary_max_jpy, salary_mid_jpy,
  skills (semicolon-joined), area, source

`category` is one of the 7 target roles. Green's own taxonomy has no
split between "AI engineer" and "machine learning engineer" (both come
from one scraped bucket, ai_ml_engineer) and no listing-level field for
"systems engineer"/"infra engineer" beyond noisy keyword search -- so
category assignment here is a keyword-rule classifier applied uniformly
to every row's title + skills, not just trusted from the source query.
"""

import json
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "jobs_merged.csv"

CATEGORIES = [
    "data_analyst",
    "data_scientist",
    "machine_learning_engineer",
    "ai_engineer",
    "systems_engineer",
    "infra_engineer",
    "it_consultant",
]

# Order matters: first matching rule wins. Checked against title + skills,
# lowercased, Japanese terms kept as-is.
CATEGORY_RULES = [
    ("it_consultant", [r"itコンサル", r"プリセールス", r"\bconsultant\b"]),
    ("infra_engineer", [r"インフラ", r"devops", r"\bsre\b", r"ネットワーク.*運用", r"クラウドエンジニア"]),
    ("data_scientist", [r"データサイエンティスト", r"\bdata scientist\b"]),
    ("data_analyst", [r"データアナリスト", r"ビジネスアナリスト", r"\bdata analyst\b"]),
    ("machine_learning_engineer", [r"機械学習", r"\bml エンジニア\b", r"\bmachine learning\b"]),
    ("ai_engineer", [r"\bai\b", r"ａｉ", r"人工知能"]),
    ("systems_engineer", [r"システムエンジニア", r"システム開発", r"汎用系", r"\bse\b"]),
]


def classify(text: str) -> str | None:
    t = text.lower()
    for category, patterns in CATEGORY_RULES:
        for p in patterns:
            if re.search(p, t):
                return category
    return None


def parse_salary_man_yen(text: str | None):
    """'500万円〜1500万円' -> (5_000_000, 15_000_000). Returns (None, None) if unparseable."""
    if not text:
        return None, None
    nums = re.findall(r"([\d,]+)万円", text)
    if not nums:
        return None, None
    vals = [int(n.replace(",", "")) * 10_000 for n in nums]
    if len(vals) == 1:
        return vals[0], vals[0]
    return min(vals), max(vals)


def load_green() -> pd.DataFrame:
    rows = []
    for path in sorted(RAW_DIR.glob("green_*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["title"] = df["posting_title"].fillna("") + " " + df["role_label"].fillna("")
    df["skills_text"] = df["skill_names"].apply(lambda s: " ".join(s) if isinstance(s, list) else "")
    df["category"] = (df["title"] + " " + df["skills_text"]).apply(classify)
    df = df[df["category"].notna()].copy()

    salaries = df["salary_text"].apply(parse_salary_man_yen)
    df["salary_min_jpy"] = salaries.apply(lambda t: t[0])
    df["salary_max_jpy"] = salaries.apply(lambda t: t[1])
    df["skills"] = df["skill_names"].apply(lambda s: ";".join(s) if isinstance(s, list) else "")
    df["area"] = df["area_name"]
    df["source"] = "green_scrape"

    return df[["title", "category", "salary_min_jpy", "salary_max_jpy", "skills", "area", "source"]]


USD_TO_JPY = 161.5  # fixed snapshot rate, mid-December 2026 -- not live


def load_kaggle_bootstrap() -> pd.DataFrame:
    """ai-jobs.net salary survey (CC0, mirrored at
    github.com/foorilla/ai-jobs-net-salaries -- the source behind several
    Kaggle re-uploads, no login needed to fetch directly). See README.
    """
    path = RAW_DIR / "kaggle_salaries.csv"
    if not path.exists():
        print(f"[clean_merge] {path.name} not found, skipping bootstrap dataset "
              "(see README for download instructions)")
        return pd.DataFrame()

    raw = pd.read_csv(path)
    # Column names vary by dataset version; adjust these to match whatever
    # file you actually have. Prefer the pre-converted USD column over the
    # raw 'salary' column, which is in each row's local currency.
    title_col = next((c for c in raw.columns if c.lower() in ("job_title", "title", "role")), None)
    salary_col = next((c for c in raw.columns if "salary_in_usd" in c.lower()), None)
    if salary_col is None:
        salary_col = next((c for c in raw.columns if "salary" in c.lower() and "jpy" not in c.lower()), None)
    country_col = next(
        (c for c in raw.columns if c.lower() in ("employee_residence", "country", "residence")), None
    )
    if title_col is None or salary_col is None:
        print("[clean_merge] kaggle_salaries.csv columns not recognized, skipping")
        return pd.DataFrame()

    if country_col:
        raw = raw[raw[country_col].astype(str).str.upper().isin(["JP", "JAPAN"])]
    else:
        print("[clean_merge] no country column found, cannot filter to Japan -- skipping")
        return pd.DataFrame()

    raw["category"] = raw[title_col].astype(str).apply(classify)
    raw = raw[raw["category"].notna()].copy()
    salary_jpy = pd.to_numeric(raw[salary_col], errors="coerce") * USD_TO_JPY
    raw["salary_min_jpy"] = salary_jpy
    raw["salary_max_jpy"] = salary_jpy
    raw["skills"] = ""
    raw["area"] = "Japan"
    raw["source"] = "kaggle_bootstrap"
    raw["title"] = raw[title_col]

    return raw[["title", "category", "salary_min_jpy", "salary_max_jpy", "skills", "area", "source"]]


def main():
    green_df = load_green()
    kaggle_df = load_kaggle_bootstrap()
    merged = pd.concat([green_df, kaggle_df], ignore_index=True)
    merged = merged.dropna(subset=["salary_min_jpy"])
    merged["salary_mid_jpy"] = (merged["salary_min_jpy"] + merged["salary_max_jpy"]) / 2

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_PATH, index=False)
    print(f"wrote {len(merged)} rows to {OUT_PATH}")
    print(merged["category"].value_counts())


if __name__ == "__main__":
    main()
