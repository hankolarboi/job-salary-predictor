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
  Requires a free app ID from https://www.e-stat.go.jp/api/ (no credit card).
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
cp .env.example .env   # fill in ESTAT_APP_ID
```

## Pipeline

1. `python scraper/green_scraper.py` — scrape job listings into `data/raw/`
2. `python estat/fetch_wage_stats.py` — pull government wage benchmarks
3. `python model/clean_merge.py` — normalize + merge into `data/processed/`
4. `python model/train.py` — train salary regressor + job-category classifier
5. `streamlit run dashboard/app.py` — run the dashboard locally
