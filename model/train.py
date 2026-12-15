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

Usage:
    python train.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import train_test_split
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
        ("text", TfidfVectorizer(max_features=2000, ngram_range=(1, 2)), "text"),
    ])
    pipe = Pipeline([
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print("=== salary_model ===")
    print(f"MAE: {mae:,.0f} JPY (median salary: {target.median():,.0f} JPY)")
    joblib.dump(pipe, MODEL_DIR / "salary_model.pkl")
    return pipe


def main():
    df = load_data()
    print(f"loaded {len(df)} rows")
    train_category_model(df)
    train_salary_model(df)


if __name__ == "__main__":
    main()
