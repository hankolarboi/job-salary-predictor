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
- Existing public dataset — bootstraps the model before the scraper has
  accumulated enough volume. Recommended:
  [Global AI, ML & Data Science Salaries 2020-2026](https://www.kaggle.com/datasets/hitarthjain0/global-ai-ml-data-science-salaries-2026)
  (151k real, self-reported salaries, includes a Japan subset). Requires a
  free Kaggle login to download — save the CSV as
  `data/raw/kaggle_salaries.csv`. `model/clean_merge.py` auto-detects
  common column name variants, but check them against whatever version
  you actually download.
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

Status as of first run: 2,089 listings scraped across the 6 Green search
buckets, 1,089 survived salary-parsing + categorization, category classifier
~82% accuracy, salary regressor MAE ~¥1.33M against a ¥6.5M median. Re-running
the scraper periodically (it checkpoints and skips already-seen listings) will
grow the dataset and should improve both.

## Deploying (free, no credit card) — manual steps

Both of these need your own login, so they're not something I can do for
you. Everything else (scrape → train → aggregate → dashboard) is already
done and committed locally in this repo's git history.

1. Create a new repo on github.com (your own account) and push this one:
   ```bash
   git remote add origin <your-new-repo-url>
   git push -u origin main
   ```
2. Go to https://share.streamlit.io, sign in with GitHub, "New app", point
   it at this repo with `dashboard/app.py` as the entry point. Free tier,
   no card required.

If you also want the Kaggle bootstrap data wired in, grab the free
download noted under Data sources above, then re-run steps 3-5 of the
pipeline before redeploying.
