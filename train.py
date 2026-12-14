"""
Rebuild the AQI category model from aqi_cleaned.csv.

    python train.py                      # train, evaluate, save aqi_model.pkl
    python train.py --out new_model.pkl  # save somewhere else
    python train.py --evaluate-only      # score the existing aqi_model.pkl

What it does (matches the original training run):
  * features: AQI, lags 1/2/3/7, 3/7-day rolling means, Month, DayOfWeek,
    DayOfYear, Month_sin, Month_cos and one-hot City_<name> (38 columns)
  * target:   the next day's AQI category (the `Target` column)
  * split:    chronological. Train on rows before 2020-01-01, test on the rest,
    so the test set is genuinely "future" data
  * model:    median imputer + class-weighted Random Forest
              (300 trees, max_depth 15, min_samples_split 5, min_samples_leaf 2)

The saved file is a dict {model, feature_columns, cities, ...} which
predictor.py loads directly. It is compressed (about 34 MB instead of 108 MB).
Metrics are written to model_metrics.json, which the web app displays.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from predictor import CATEGORY_ORDER

BASE_DIR = Path(__file__).resolve().parent
NUMERIC_FEATURES = [
    "AQI", "AQI_lag_1", "AQI_lag_2", "AQI_lag_3", "AQI_lag_7",
    "AQI_rolling_3", "AQI_rolling_7",
    "Month", "DayOfWeek", "DayOfYear", "Month_sin", "Month_cos",
]
RF_PARAMS = dict(
    n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
    class_weight="balanced", random_state=42, n_jobs=-1,
)


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    missing = [c for c in ["Date", "City", "Target", *NUMERIC_FEATURES] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name} is missing columns: {missing}")
    df = df.dropna(subset=["Target"])
    df = df[df["Target"].isin(CATEGORY_ORDER)]
    # Keep the file's row order (city, then date). Random Forest results depend on
    # row order even with a fixed random_state, and this order reproduces the
    # original model exactly.
    return df.reset_index(drop=True)


def make_xy(df: pd.DataFrame, cities: list[str]) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    feature_columns = NUMERIC_FEATURES + [f"City_{c}" for c in cities]
    X = df[NUMERIC_FEATURES].astype(float).copy()
    for c in cities:
        X[f"City_{c}"] = (df["City"] == c).astype(float)
    return X[feature_columns], df["Target"].astype(str), feature_columns


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(**RF_PARAMS)),
    ])


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    report = classification_report(y, pred, labels=CATEGORY_ORDER, output_dict=True, zero_division=0)
    print(classification_report(y, pred, labels=CATEGORY_ORDER, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred, labels=CATEGORY_ORDER)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=CATEGORY_ORDER, columns=CATEGORY_ORDER).to_string())
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "per_class_f1": {c: round(report[c]["f1-score"], 4) for c in CATEGORY_ORDER},
        "confusion_matrix": cm.tolist(),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=BASE_DIR / "aqi_cleaned.csv")
    ap.add_argument("--out", type=Path, default=BASE_DIR / "aqi_model.pkl")
    ap.add_argument("--metrics", type=Path, default=BASE_DIR / "model_metrics.json")
    ap.add_argument("--test-start", default="2020-01-01", help="first date of the test period")
    ap.add_argument("--evaluate-only", action="store_true", help="score the existing model, do not train")
    args = ap.parse_args(argv)

    df = load_dataset(args.data)
    split = pd.Timestamp(args.test_start)
    train_df, test_df = df[df["Date"] < split], df[df["Date"] >= split]
    if train_df.empty or test_df.empty:
        raise SystemExit("The split date leaves the train or test set empty.")

    if args.evaluate_only:
        bundle = joblib.load(args.out)
        cities, model = list(bundle["cities"]), bundle["model"]
        X_test, y_test, _ = make_xy(test_df, cities)
        print(f"Evaluating {args.out.name} on {len(test_df):,} rows from {args.test_start}\n")
        evaluate(model, X_test, y_test)
        return

    cities = sorted(df["City"].unique().tolist())
    X_train, y_train, feature_columns = make_xy(train_df, cities)
    X_test, y_test, _ = make_xy(test_df, cities)
    print(f"Train: {len(X_train):,} rows ({train_df.Date.min():%Y-%m-%d} to {train_df.Date.max():%Y-%m-%d})")
    print(f"Test:  {len(X_test):,} rows ({test_df.Date.min():%Y-%m-%d} to {test_df.Date.max():%Y-%m-%d})")
    print(f"Features: {len(feature_columns)}, cities: {len(cities)}\n")

    model = build_pipeline()
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"Trained in {time.time() - t0:.1f}s\n")

    metrics = evaluate(model, X_test, y_test)
    metrics.update({
        "test_start": args.test_start,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "model": "Pipeline(SimpleImputer(median) -> RandomForestClassifier)",
        "params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"\nAccuracy {metrics['accuracy']:.4f}   Macro F1 {metrics['macro_f1']:.4f}")

    bundle = {"model": model, "feature_columns": feature_columns, "cities": cities,
              "sklearn_version": sklearn.__version__, "test_start": args.test_start}
    joblib.dump(bundle, args.out, compress=3)
    args.metrics.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {args.out.name} ({args.out.stat().st_size / 1e6:.1f} MB) and {args.metrics.name}")


if __name__ == "__main__":
    main()
