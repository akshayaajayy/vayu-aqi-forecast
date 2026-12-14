"""
Historical data access for the dashboard charts.

Reads aqi_cleaned.csv once at startup. Column names are matched
case-insensitively; the file needs a date column, a city column and an AQI
column. An AQI category column is used if present, otherwise the category is
derived from the AQI value using the CPCB bands.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from predictor import CATEGORY_ORDER

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_BINS = [-0.001, 50, 100, 200, 300, 400, float("inf")]


class DataLoadError(RuntimeError):
    pass


def _find(columns, candidates):
    lookup = {c.strip().lower(): c for c in columns}
    for name in candidates:
        if name in lookup:
            return lookup[name]
    return None


class HistoricalData:
    def __init__(self, df: pd.DataFrame, source: str):
        self.df = df
        self.source = source
        self.cities = sorted(df["City"].unique().tolist())

    @classmethod
    def load(cls, path: Path) -> "HistoricalData":
        path = Path(path)
        if not path.exists():
            raise DataLoadError("aqi_cleaned.csv not found. Place it in the project folder.")
        try:
            raw = pd.read_csv(path)
        except Exception as exc:
            raise DataLoadError(f"Could not read {path.name}: {exc}") from exc

        date_col = _find(raw.columns, ["date", "datetime", "day"])
        city_col = _find(raw.columns, ["city"])
        aqi_col = _find(raw.columns, ["aqi"])
        bucket_col = _find(raw.columns, ["aqi_bucket", "aqi_category", "category", "bucket"])
        if not (date_col and city_col and aqi_col):
            raise DataLoadError(
                f"{path.name} needs Date, City and AQI columns (found: {list(raw.columns)})."
            )

        df = pd.DataFrame(
            {
                "Date": pd.to_datetime(raw[date_col], errors="coerce"),
                "City": raw[city_col].astype(str).str.strip(),
                "AQI": pd.to_numeric(raw[aqi_col], errors="coerce"),
            }
        )
        if bucket_col:
            df["Category"] = raw[bucket_col].astype(str).str.strip()

        # Dashboard statistics only use rows that actually have a date and an AQI.
        df = df.dropna(subset=["Date", "AQI"])
        df = df[df["AQI"] >= 0]
        if df.empty:
            raise DataLoadError(f"{path.name} has no usable rows.")

        derived = pd.cut(df["AQI"], bins=_BINS, labels=CATEGORY_ORDER).astype(str)
        if "Category" in df and set(df["Category"].unique()).issubset(set(CATEGORY_ORDER)):
            pass  # trust the dataset's own labels
        else:
            df["Category"] = derived

        df["Month"] = df["Date"].dt.month
        return cls(df.reset_index(drop=True), path.name)

    # ----------------------------------------------------------------- views
    def _subset(self, city: str | None) -> pd.DataFrame:
        if city and city != "All":
            return self.df[self.df["City"] == city]
        return self.df

    def dashboard(self, city: str | None) -> dict:
        if city and city != "All" and city not in self.cities:
            raise KeyError(city)
        sub = self._subset(city)

        trend = sub.set_index("Date")["AQI"].resample("MS").mean().dropna()

        comparison = self.df.groupby("City")["AQI"].mean().sort_values(ascending=False)

        counts = sub["Category"].value_counts()
        distribution = [int(counts.get(c, 0)) for c in CATEGORY_ORDER]

        seasonal_city = sub.groupby("Month")["AQI"].mean().reindex(range(1, 13))
        seasonal_all = self.df.groupby("Month")["AQI"].mean().reindex(range(1, 13))

        def clean(series):
            return [None if pd.isna(v) else round(float(v), 1) for v in series]

        return {
            "available": True,
            "city": city or "All",
            "summary": {
                "rows": int(len(sub)),
                "cities": len(self.cities),
                "date_min": sub["Date"].min().strftime("%Y-%m-%d"),
                "date_max": sub["Date"].max().strftime("%Y-%m-%d"),
                "mean_aqi": round(float(sub["AQI"].mean()), 1),
            },
            "trend": {"x": [d.strftime("%Y-%m-%d") for d in trend.index], "y": clean(trend)},
            "comparison": {"cities": comparison.index.tolist(), "mean": clean(comparison)},
            "distribution": {"labels": CATEGORY_ORDER, "counts": distribution},
            "seasonal": {
                "months": MONTH_NAMES,
                "city": clean(seasonal_city),
                "overall": clean(seasonal_all),
            },
        }
