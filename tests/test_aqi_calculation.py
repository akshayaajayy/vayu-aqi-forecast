import math

import pytest

from live_data import overall_aqi, sub_index


@pytest.mark.parametrize("pollutant, conc, expected", [
    ("PM2.5", 0, 0), ("PM2.5", 30, 50), ("PM2.5", 45, 75), ("PM2.5", 90, 200), ("PM2.5", 250, 400),
    ("PM10", 100, 100), ("PM10", 300, 250), ("PM10", 430, 400),
    ("NO2", 80, 100), ("NO2", 230, 250),
    ("SO2", 380, 200), ("O3", 100, 100), ("O3", 188, 250),
    ("CO", 1.5, 75), ("CO", 10, 200),
])
def test_cpcb_sub_index(pollutant, conc, expected):
    assert sub_index(pollutant, conc) == pytest.approx(expected)


def test_sub_index_continues_above_scale():
    assert sub_index("PM2.5", 380) == pytest.approx(500)
    assert sub_index("PM2.5", 510) == pytest.approx(600)


@pytest.mark.parametrize("bad", [None, float("nan"), -1, float("inf")])
def test_sub_index_rejects_bad_values(bad):
    assert math.isnan(sub_index("PM10", bad))


def test_overall_aqi_is_highest_sub_index():
    aqi = overall_aqi({"PM2.5": 45, "PM10": 300, "NO2": 30})
    assert aqi == pytest.approx(250)


def test_overall_aqi_needs_particulate_matter():
    assert math.isnan(overall_aqi({"NO2": 100, "SO2": 50, "O3": 60}))


def test_overall_aqi_needs_three_pollutants():
    assert math.isnan(overall_aqi({"PM2.5": 45, "PM10": 80}))
    assert math.isnan(overall_aqi({"PM2.5": 45, "PM10": 80, "NO2": float("nan")}))
