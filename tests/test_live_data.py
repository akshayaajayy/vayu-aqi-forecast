import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

import live_data
from conftest import synthetic_hourly
from live_data import IST, LiveDataError, build_inputs, live_inputs

TODAY = pd.Timestamp("2026-12-14")
NOW = datetime(2026, 12, 14, 15, 30, tzinfo=IST)


def pm10_by_day(days_back):
    return 50 + 5 * days_back        # PM10 between 50 and 100 maps 1:1 to its sub-index


def test_build_inputs_matches_hand_calculation():
    out = build_inputs(synthetic_hourly(TODAY, pm10_by_day), NOW)
    v = out["values"]
    assert out["date"] == "2026-12-14"
    assert out["as_of"] == "2026-12-14 16:00"
    # 24 h to 16:00: 16 hours today at 50 and 8 hours yesterday at 55
    assert v["aqi"] == pytest.approx(round((16 * 50 + 8 * 55) / 24, 1))
    assert (v["lag1"], v["lag2"], v["lag3"], v["lag7"]) == (55, 60, 65, 85)
    assert v["roll3"] == pytest.approx(60)
    assert v["roll7"] == pytest.approx(70)


def test_future_hours_are_ignored():
    hourly = synthetic_hourly(TODAY, pm10_by_day)
    hourly.loc[hourly.index > TODAY + pd.Timedelta(hours=15), "PM10"] = 999   # forecast hours
    assert build_inputs(hourly, NOW)["values"]["aqi"] < 100


def test_missing_past_day_raises():
    hourly = synthetic_hourly(TODAY, pm10_by_day)
    day = TODAY - pd.Timedelta(days=2)
    hourly.loc[(hourly.index >= day) & (hourly.index < day + pd.Timedelta(days=1)), ["PM2.5", "PM10"]] = None
    with pytest.raises(LiveDataError):
        build_inputs(hourly, NOW)


def test_unknown_city_raises():
    with pytest.raises(LiveDataError):
        live_inputs("Atlantis", now=NOW, fetch=lambda lat, lon: None)


def test_results_are_cached():
    calls = []

    def fake_fetch(lat, lon):
        calls.append((lat, lon))
        return synthetic_hourly(TODAY, pm10_by_day)

    a = live_inputs("Delhi", now=NOW, fetch=fake_fetch)
    b = live_inputs("Delhi", now=NOW, fetch=fake_fetch)
    assert a is b and len(calls) == 1
    assert a["city"] == "Delhi" and "not CPCB station readings" in a["note"]


def test_fetch_hourly_parses_and_converts_co(monkeypatch):
    payload = {"hourly": {"time": ["2026-12-14T00:00", "2026-12-14T01:00"],
                          "pm2_5": [10, 12], "pm10": [20, None], "nitrogen_dioxide": [5, 6],
                          "sulphur_dioxide": [1, 2], "carbon_monoxide": [500, 1500], "ozone": [30, 31]}}
    monkeypatch.setattr(live_data.urllib.request, "urlopen",
                        lambda req, timeout: io.BytesIO(json.dumps(payload).encode()))
    df = live_data.fetch_hourly(28.6, 77.2)
    assert list(df["CO"]) == [0.5, 1.5]
    assert pd.isna(df["PM10"].iloc[1])


def test_fetch_hourly_network_error(monkeypatch):
    def boom(req, timeout):
        raise OSError("down")
    monkeypatch.setattr(live_data.urllib.request, "urlopen", boom)
    with pytest.raises(LiveDataError):
        live_data.fetch_hourly(28.6, 77.2)


def test_every_training_city_has_coordinates():
    csv = Path(__file__).resolve().parents[1] / "aqi_cleaned.csv"
    if not csv.exists():
        pytest.skip("aqi_cleaned.csv not present")
    cities = set(pd.read_csv(csv, usecols=["City"])["City"])
    assert cities == set(live_data.CITY_COORDS)
