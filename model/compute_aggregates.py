"""
Pre-compute public-safe aggregates from the scraped dataset.
============================================================
jobs_merged.csv is close to a row-level reproduction of Green's listings
(title, salary, skills per posting) -- fine to use locally, but not safe
to publish in a public repo per Green's ToS (Article 11, personal-use
only). This script boils it down to summary statistics and skill
counts only, with no individual posting recoverable from the output --
that's what the dashboard actually ships with.

Usage:
    python compute_aggregates.py
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "jobs_merged.csv"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "aggregates.json"


def box_stats(values: pd.Series) -> dict:
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower_fence = max(values.min(), q1 - 1.5 * iqr)
    upper_fence = min(values.max(), q3 + 1.5 * iqr)
    outliers = values[(values < lower_fence) | (values > upper_fence)].tolist()
    return {
        "count": int(values.count()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "mean": float(values.mean()),
        "lower_fence": float(lower_fence),
        "upper_fence": float(upper_fence),
        "outliers": outliers,
    }


def main():
    df = pd.read_csv(DATA_PATH)

    salary_by_category = {}
    top_skills_by_category = {}
    for category, sub in df.groupby("category"):
        salary_by_category[category] = box_stats(sub["salary_mid_jpy"].dropna())

        skill_counts = Counter()
        for s in sub["skills"].dropna():
            skill_counts.update(x for x in s.split(";") if x)
        top_skills_by_category[category] = skill_counts.most_common(10)

    aggregates = {
        "total_postings": int(len(df)),
        "overall_median_salary": float(df["salary_mid_jpy"].median()),
        "salary_by_category": salary_by_category,
        "top_skills_by_category": top_skills_by_category,
        "areas": sorted(
            df["area"].dropna().apply(lambda a: a.split(",")[0].split("、")[0].strip()).unique().tolist()
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(aggregates, ensure_ascii=False, indent=1))
    print(f"wrote aggregates for {aggregates['total_postings']} postings to {OUT_PATH}")


if __name__ == "__main__":
    main()
