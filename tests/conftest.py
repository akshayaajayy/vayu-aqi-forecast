import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictor import CATEGORY_ORDER, AQIPredictor  # noqa: E402
import live_data  # noqa: E402

BASE = ["AQI", "AQI_lag_1", "AQI_lag_2", "AQI_lag_3", "AQI_lag_7", "AQI_rolling_3", "AQI_rolling_7",
        "Month", "DayOfWeek", "DayOfYear", "Month_sin", "Month_cos"]


@pytest.fixture(scope="session")
def fake_predictor():
    """A tiny real scikit-learn pipeline with the app's feature layout (fast, no 34 MB file)."""
    cities = ["Delhi", "Mumbai"]
    cols = BASE + [f"City_{c}" for c in cities]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 400, size=(120, len(cols))), columns=cols)
    y = [CATEGORY_ORDER[i % 6] for i in range(120)]
    model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("classifier", RandomForestClassifier(n_estimators=5, random_state=0))]).fit(X, y)
    p = AQIPredictor(model=model, feature_columns=cols, cities=cities,
                     classes=[str(c) for c in model.classes_], source="fake")
    p._validate()
    return p


@pytest.fixture(autouse=True)
def _clear_live_cache():
    live_data.clear_cache()
    yield
    live_data.clear_cache()


def synthetic_hourly(today: pd.Timestamp, pm10_for_day, pm25=20.0) -> pd.DataFrame:
    """Hourly frame from today-9 00:00 to today 23:00. PM10 depends on days before today."""
    idx = pd.date_range(today - pd.Timedelta(days=9), today + pd.Timedelta(hours=23), freq="h")
    days_back = [(today - ts.normalize()).days for ts in idx]
    return pd.DataFrame({
        "PM2.5": pm25, "PM10": [pm10_for_day(d) for d in days_back],
        "NO2": 30.0, "SO2": 10.0, "CO": 0.5, "O3": 40.0,
    }, index=idx)
