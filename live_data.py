"""
Live inputs for the forecast form.

Hourly pollutant concentrations come from the Open-Meteo Air Quality API
(CAMS global atmospheric model, free, no API key). They are converted to
India's National AQI with the CPCB sub-index breakpoints, then turned into the
same features the model was trained on (current AQI, lags 1/2/3/7 and the
3/7-day rolling averages).

Important: these are MODELLED concentrations on a ~45 km grid, not readings
from CPCB ground stations. The model was trained on station data, so live
predictions are approximate. Every response says so.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

from features import LAGS, WINDOWS, lag_features

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
SOURCE = "Open-Meteo Air Quality API (CAMS model data)"
IST = timezone(timedelta(hours=5, minutes=30))
CACHE_SECONDS = 30 * 60
MIN_HOURS = 16          # CPCB needs at least 16 of 24 hourly values for a 24-hour average
PAST_DAYS = 9           # covers lag 7 plus the 24-hour window ending now

HOURLY_VARS = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "NO2",
    "sulphur_dioxide": "SO2",
    "carbon_monoxide": "CO",
    "ozone": "O3",
}

# Approximate city-centre coordinates for the 26 cities in the training data.
CITY_COORDS = {
    "Ahmedabad": (23.0225, 72.5714), "Aizawl": (23.7271, 92.7176),
    "Amaravati": (16.5150, 80.5160), "Amritsar": (31.6340, 74.8723),
    "Bengaluru": (12.9716, 77.5946), "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8160, 83.9187), "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2707), "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.6139, 77.2090), "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266), "Guwahati": (26.1445, 91.7362),
    "Hyderabad": (17.3850, 78.4867), "Jaipur": (26.9124, 75.7873),
    "Jorapokhar": (23.7036, 86.4141), "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639), "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777), "Patna": (25.5941, 85.1376),
    "Shillong": (25.5788, 91.8933), "Talcher": (20.9500, 85.2333),
    "Thiruvananthapuram": (8.5241, 76.9366), "Visakhapatnam": (17.6868, 83.2185),
}

# CPCB National AQI breakpoints: (concentration low, high, index low, high).
# Units: µg/m³, except CO in mg/m³. CO and O3 use the 8-hour average, the rest 24 hours.
# The last band continues linearly above 500 (as in the training data's AQI).
BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300), (120, 250, 300, 400), (250, 380, 400, 500)],
    "PM10": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200), (250, 350, 200, 300), (350, 430, 300, 400), (430, 510, 400, 500)],
    "NO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200), (180, 280, 200, 300), (280, 400, 300, 400), (400, 520, 400, 500)],
    "SO2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200), (380, 800, 200, 300), (800, 1600, 300, 400), (1600, 2400, 400, 500)],
    "CO": [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200), (10, 17, 200, 300), (17, 34, 300, 400), (34, 51, 400, 500)],
    "O3": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200), (168, 208, 200, 300), (208, 748, 300, 400), (748, 1000, 400, 500)],
}
EIGHT_HOUR = {"CO", "O3"}


class LiveDataError(RuntimeError):
    """Live inputs could not be produced; the message is safe to show users."""


# --------------------------------------------------------------- AQI maths
def sub_index(pollutant: str, conc: float) -> float:
    """CPCB sub-index for one pollutant concentration (NaN if unknown)."""
    if conc is None or not math.isfinite(conc) or conc < 0:
        return float("nan")
    bands = BREAKPOINTS[pollutant]
    for c_lo, c_hi, i_lo, i_hi in bands:
        if conc <= c_hi:
            return i_lo + (conc - c_lo) * (i_hi - i_lo) / (c_hi - c_lo)
    c_lo, c_hi, i_lo, i_hi = bands[-1]
    return i_lo + (conc - c_lo) * (i_hi - i_lo) / (c_hi - c_lo)


def overall_aqi(concentrations: dict) -> float:
    """
    National AQI = highest sub-index. CPCB requires at least three pollutants,
    one of which must be PM2.5 or PM10; otherwise the AQI is undefined (NaN).
    """
    subs = {p: sub_index(p, c) for p, c in concentrations.items()}
    subs = {p: v for p, v in subs.items() if math.isfinite(v)}
    if len(subs) < 3 or not ({"PM2.5", "PM10"} & subs.keys()):
        return float("nan")
    return max(subs.values())


def _window_concentrations(hourly: pd.DataFrame, rolling8: pd.DataFrame, start, end) -> dict:
    """Pollutant concentrations for the window [start, end) following CPCB averaging rules."""
    window = hourly[(hourly.index >= start) & (hourly.index < end)]
    out = {}
    for p in HOURLY_VARS.values():
        if p not in window:
            continue
        if p in EIGHT_HOUR:
            vals = rolling8.loc[window.index, p]
            out[p] = float(vals.max()) if vals.notna().any() else float("nan")
        else:
            col = window[p]
            out[p] = float(col.mean()) if col.notna().sum() >= MIN_HOURS else float("nan")
    return out


def daily_aqi(hourly: pd.DataFrame) -> pd.Series:
    """Daily National AQI (one value per calendar day) from an hourly concentration frame."""
    hourly = hourly.sort_index()
    rolling8 = hourly.rolling(8, min_periods=6).mean()
    days = sorted({ts.normalize() for ts in hourly.index})
    values = {}
    for day in days:
        conc = _window_concentrations(hourly, rolling8, day, day + pd.Timedelta(days=1))
        values[day] = overall_aqi(conc)
    return pd.Series(values, dtype=float).sort_index()


# ------------------------------------------------------------------- fetch
def fetch_hourly(lat: float, lon: float, timeout: float = 15.0) -> pd.DataFrame:
    """Hourly concentrations (IST timestamps, naive) in CPCB units. CO in mg/m³."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "past_days": PAST_DAYS,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "vayu-aqi-forecast/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
    except Exception as exc:
        raise LiveDataError("The live air quality service could not be reached. Try again in a minute.") from exc

    hourly = payload.get("hourly") or {}
    if "time" not in hourly:
        raise LiveDataError("The live air quality service returned no hourly data.")
    df = pd.DataFrame({name: hourly.get(key) for key, name in HOURLY_VARS.items()},
                      index=pd.to_datetime(hourly["time"]))
    df = df.apply(pd.to_numeric, errors="coerce")
    df["CO"] = df["CO"] / 1000.0      # µg/m³ -> mg/m³
    return df


# ------------------------------------------------------------ live inputs
def build_inputs(hourly: pd.DataFrame, now: datetime) -> dict:
    """
    Turn hourly concentrations into the model's form values.
    'Current AQI' is the 24-hour AQI ending at the latest hour not after `now`
    (like CPCB's own bulletin). Lags and rolling averages use full calendar days.
    """
    now_hour = pd.Timestamp(now).tz_localize(None).floor("h")
    observed = hourly[hourly.index <= now_hour].sort_index()
    if observed.empty:
        raise LiveDataError("No recent air quality data is available for this city.")

    rolling8 = hourly.sort_index().rolling(8, min_periods=6).mean()
    end = observed.index.max() + pd.Timedelta(hours=1)
    current = overall_aqi(_window_concentrations(observed, rolling8, end - pd.Timedelta(hours=24), end))
    if not math.isfinite(current):
        raise LiveDataError("Not enough recent pollutant data to calculate the current AQI.")

    today = now_hour.normalize()
    past = daily_aqi(observed[observed.index < today])
    series = past.copy()
    series[today] = current
    feats = lag_features(series).loc[today]

    values = {"aqi": current}
    for k in LAGS:
        values[f"lag{k}"] = feats[f"AQI_lag_{k}"]
    for n in WINDOWS:
        values[f"roll{n}"] = feats[f"AQI_rolling_{n}"]

    missing = [k for k, v in values.items() if v is None or not math.isfinite(v)]
    if missing:
        raise LiveDataError("Some past days have no usable data, so live values cannot be filled in. "
                            "Enter the readings manually.")

    return {
        "date": today.date().isoformat(),
        "values": {k: round(float(v), 1) for k, v in values.items()},
        "daily": [{"date": d.date().isoformat(), "aqi": None if pd.isna(v) else round(float(v), 1)}
                  for d, v in past.items()],
        "as_of": end.strftime("%Y-%m-%d %H:%M"),
    }


_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def live_inputs(city: str, now: datetime | None = None, fetch=fetch_hourly) -> dict:
    """Live form values for a supported city, cached for 30 minutes."""
    if city not in CITY_COORDS:
        raise LiveDataError(f"Live data is not available for '{city}'.")
    with _lock:
        hit = _cache.get(city)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]

    now = now or datetime.now(IST)
    lat, lon = CITY_COORDS[city]
    result = build_inputs(fetch(lat, lon), now)
    result.update({
        "city": city,
        "source": SOURCE,
        "note": "Estimated from modelled pollutant data, not CPCB station readings. Review before relying on it.",
    })
    with _lock:
        _cache[city] = (time.time(), result)
    return result


def clear_cache() -> None:
    with _lock:
        _cache.clear()
