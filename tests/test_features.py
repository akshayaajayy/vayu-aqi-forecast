from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import lag_features, seasonal_features

CSV = Path(__file__).resolve().parents[1] / "aqi_cleaned.csv"


def test_rolling_excludes_today_and_skips_gaps():
    s = pd.Series([100.0, 200.0, 300.0, 400.0],
                  index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"]))
    f = lag_features(s)
    row = f.loc["2024-01-05"]
    assert row["AQI"] == 400
    assert row["AQI_lag_1"] == 300
    assert np.isnan(row["AQI_lag_2"])                      # 2024-01-03 is missing
    assert row["AQI_lag_3"] == 200
    assert row["AQI_rolling_3"] == pytest.approx(250)      # mean of 01-02 and 01-04, today excluded
    assert row["AQI_rolling_7"] == pytest.approx(200)


@pytest.mark.skipif(not CSV.exists(), reason="aqi_cleaned.csv not present")
def test_lag_1_matches_training_data_exactly():
    df = pd.read_csv(CSV, parse_dates=["Date"])
    for city, g in df.groupby("City"):
        f = lag_features(g.set_index("Date")["AQI"]).loc[g["Date"]]
        np.testing.assert_allclose(f["AQI_lag_1"].to_numpy(), g["AQI_lag_1"].to_numpy(), equal_nan=True,
                                   err_msg=city)


def test_seasonal_features():
    f = seasonal_features(date(2026, 12, 14))
    assert f["Month"] == 12 and f["DayOfWeek"] == 0 and f["DayOfYear"] == 348
    assert f["Month_sin"] == pytest.approx(0, abs=1e-12) and f["Month_cos"] == pytest.approx(1)
