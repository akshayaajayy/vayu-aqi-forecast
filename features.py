"""
Time-series features shared by training and live data.

These definitions reproduce the columns in aqi_cleaned.csv:
  AQI_lag_k      AQI exactly k calendar days earlier (NaN if that day is missing)
  AQI_rolling_n  mean AQI of the previous n calendar days, excluding the current
                 day; missing days are skipped (at least one value required)
Seasonal terms are built from the date of the current reading.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 7)
WINDOWS = (3, 7)


def seasonal_features(d: date) -> dict:
    month = d.month
    return {
        "Month": month,
        "DayOfWeek": d.weekday(),                 # Monday=0 (pandas convention)
        "DayOfYear": d.timetuple().tm_yday,
        "Month_sin": float(np.sin(2 * np.pi * month / 12)),
        "Month_cos": float(np.cos(2 * np.pi * month / 12)),
    }


def lag_features(daily_aqi: pd.Series) -> pd.DataFrame:
    """
    daily_aqi: AQI indexed by date for ONE city. Gaps are allowed.
    Returns a DataFrame on a complete daily calendar with AQI, lags and rolling means.
    """
    s = daily_aqi.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index().asfreq("D")
    out = pd.DataFrame({"AQI": s})
    for k in LAGS:
        out[f"AQI_lag_{k}"] = s.shift(k)
    for n in WINDOWS:
        out[f"AQI_rolling_{n}"] = s.shift(1).rolling(n, min_periods=1).mean()
    return out
