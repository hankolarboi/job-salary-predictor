"""
Train salary regressor + job-category classifier.
============================================================
Two independent models sharing the same TF-IDF text features
(title + skills):

  1. category_model  - predicts one of the 7 target job categories
                        from the free-text title + skills (useful for
                        "what role does this person/posting look like").
  2. salary_model     - predicts annual salary (JPY) from category +
                        area + the same text features.

The salary model fits log1p(salary) rather than salary directly --
postings are heavily right-skewed (a handful of >20M JPY outliers next
to a 6.5M median), and a plain regressor spends its error budget
chasing those instead of the bulk of the distribution. It also runs a
small cross-validated hyperparameter search instead of one fixed guess.

Usage:
    python train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "jobs_merged.csv"
MODEL_DIR = Path(__file__).resolve().parent
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def simplify_area(area: str) -> str:
    if not isinstance(area, str) or not area:
        return "unknown"
    first = area.split(",")[0].split("、")[0].strip()
    return first or "unknown"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["area_simple"] = df["area"].apply(simplify_area)
    df["text"] = df["title"].fillna("") + " " + df["skills"].fillna("").str.replace(";", " ")
    return df


def train_category_model(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
    )
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2))),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    print("=== category_model ===")
    print("accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    joblib.dump(pipe, MODEL_DIR / "category_model.pkl")
    return pipe


def train_salary_model(df: pd.DataFrame):
    features = df[["category", "area_simple", "text"]]
    target = df["salary_mid_jpy"]
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer([
        ("cat_area", OneHotEncoder(handle_unknown="ignore"), ["category", "area_simple"]),
        ("text", TfidfVectorizer(), "text"),
    ])
    # Ridge beat GradientBoostingRegressor/RandomForest/ExtraTrees in 5-fold
    # CV on this dataset (~1.29M vs ~1.33-1.40M MAE) -- sparse TF-IDF + one-hot
    # features on ~1k rows favors a linear model over tree ensembles, which
    # have too few samples per leaf to split reliably at this scale.
    base_pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", Ridge()),
    ])
    # log1p the target so the regressor optimizes the bulk of the
    # distribution instead of being dominated by high-salary outliers;
    # predict()/score() transparently work in original JPY.
    model = TransformedTargetRegressor(
        regressor=base_pipe, func=np.log1p, inverse_func=np.expm1
    )

    param_dist = {
        "regressor__prep__text__max_features": [1000, 2000, 3000, 5000],
        "regressor__prep__text__ngram_range": [(1, 1), (1, 2)],
        "regressor__prep__text__min_df": [1, 2, 3, 5],
        "regressor__reg__alpha": [1, 2, 5, 10, 20, 50, 100],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        model, param_dist, n_iter=30, cv=cv,
        scoring="neg_mean_absolute_error", random_state=42, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    preds = best.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print("=== salary_model ===")
    print("best params:", search.best_params_)
    print(f"CV MAE: {-search.best_score_:,.0f} JPY")
    print(f"held-out test MAE: {mae:,.0f} JPY (median salary: {target.median():,.0f} JPY)")
    joblib.dump(best, MODEL_DIR / "salary_model.pkl")
    return best


def main():
    df = load_data()
    print(f"loaded {len(df)} rows")
    train_category_model(df)
    train_salary_model(df)


if __name__ == "__main__":
    main()
