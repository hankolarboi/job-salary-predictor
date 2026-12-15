# Job Salary & Position Predictor (Japan IT jobs)

Predicts salary and job category for Japanese IT roles:
data analyst, data scientist, ML engineer, systems engineer,
infra engineer, IT consultant, AI engineer.

## Data sources

- **Green (green-japan.com)** job listings — scraped for personal/research
  use only. Green's ToS (Article 11) prohibits reproducing or publishing
  scraped content beyond personal use, so the dashboard only shows
  aggregated stats/predictions, never raw scraped listings.
- **e-Stat** (Japanese government Basic Survey on Wage Structure) — official
  salary-by-occupation benchmarks, used to sanity-check scraped figures.
  Downloaded directly, no account/API key needed. Only 3 of our 7 categories
  have a government equivalent (Japan's official occupational classification
  predates titles like "data scientist"): システムコンサルタント・設計者 →
  it_consultant (¥8.89M), ソフトウェア作成者 → systems_engineer (¥5.78M),
  その他の情報処理・通信技術者 → infra_engineer (¥6.10M). Saved to
  `data/raw/estat_wage_by_occupation.csv` (148 occupations economy-wide,
  gitignored like the rest of data/raw — but this one's public data, safe
  to keep if you want it tracked).
- **ai-jobs.net salary survey** — bootstraps the model before the scraper has
  accumulated enough volume. The Kaggle mirrors of this dataset need a free
  login, but the source itself doesn't: CC0 public domain, mirrored at
  [github.com/foorilla/ai-jobs-net-salaries](https://github.com/foorilla/ai-jobs-net-salaries),
  fetched directly with no account needed. 151k international self-reported
  salaries, filtered to the 34 Japan-resident rows (small, but they land
  right in our weakest categories: data analyst, data scientist, ML/AI
  engineer). USD converted to JPY at a fixed snapshot rate (¥161.5/$,
  mid-December 2026) since the dataset doesn't report local currency for
  every row. Saved as `data/raw/kaggle_salaries.csv` (filename kept for
  continuity with `model/clean_merge.py`, despite not coming from Kaggle).
- Wantedly was considered but is currently offline (company-wide outage
  from a security incident, Dec 2026) — dropped from the data sources.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

1. `python scraper/green_scraper.py` — scrape job listings into `data/raw/`
2. `python estat/fetch_wage_stats.py` — pull government wage benchmarks
3. `python model/clean_merge.py` — normalize + merge into `data/processed/jobs_merged.csv`
   (row-level, gitignored — not safe to publish, see Data sources above)
4. `python model/train.py` — train salary regressor + job-category classifier
5. `python model/compute_aggregates.py` — boil jobs_merged.csv down to
   `data/processed/aggregates.json` (quartiles + skill counts only, no
   individual posting recoverable — this is what's safe to publish and what
   the dashboard actually reads)
6. `streamlit run dashboard/app.py` — run the dashboard locally

Status: 3,084 Green listings scraped + 34 ai-jobs.net Japan rows = 1,587
rows survived salary-parsing + categorization. Category classifier ~91%
accuracy, salary regressor MAE ~¥1.4M against a ¥6.25M median (Ridge on
log1p(salary), picked over GradientBoosting/RandomForest/ExtraTrees/
ElasticNet via 5-fold CV -- sparse TF-IDF + one-hot on ~1.5k rows favors a
linear model). Re-running the scraper periodically (it checkpoints and
skips already-seen listings) will grow the dataset and should improve
both further.

## Deployed

Live at https://job-salary-predictor-m5fetzvdxmcomsvv9ktmyi.streamlit.app/,
deployed from this repo's `main` branch via Streamlit Community Cloud
(free tier, no card). `requirements.txt` and `runtime.txt` pin exact
dependency + Python versions to match what trained the committed
`model/*.pkl` files -- scikit-learn's pickle format isn't stable across
versions, so an unpinned cloud environment will fail to unpickle them.

To redeploy after retraining: commit the updated `.pkl` files and
`data/processed/aggregates.json`, then `git push` -- Streamlit Cloud
rebuilds automatically on push to the connected branch.
