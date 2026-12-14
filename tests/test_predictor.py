from pathlib import Path

import pytest

from predictor import CATEGORY_ORDER, AQIPredictor, ValidationError

GOOD = {"city": "Delhi", "date": "2026-12-14", "aqi": 182, "lag1": 175, "lag2": 168,
        "lag3": 190, "lag7": 160, "roll3": 175, "roll7": 171}


def test_predict_returns_all_categories(fake_predictor):
    r = fake_predictor.predict(GOOD)
    assert r["category"] in CATEGORY_ORDER
    assert [p["category"] for p in r["probabilities"]] == CATEGORY_ORDER
    assert sum(p["probability"] for p in r["probabilities"]) == pytest.approx(1)
    assert r["forecast_date"] == "2026-12-15" and r["warnings"] == []


def test_build_features_layout(fake_predictor):
    clean, _ = fake_predictor.validate_inputs(GOOD)
    X = fake_predictor.build_features(clean)
    assert list(X.columns) == fake_predictor.feature_columns
    assert X.loc[0, "City_Delhi"] == 1 and X.loc[0, "City_Mumbai"] == 0
    assert X.loc[0, "AQI_lag_7"] == 160 and X.loc[0, "DayOfWeek"] == 0


@pytest.mark.parametrize("field, value, fragment", [
    ("aqi", "", "required"), ("lag1", "abc", "number"), ("lag2", -5, "negative"),
    ("roll7", 3000, "unrealistically"), ("city", "Atlantis", "not supported"), ("date", "14/12/2026", "valid date"),
])
def test_validation_errors(fake_predictor, field, value, fragment):
    with pytest.raises(ValidationError) as exc:
        fake_predictor.validate_inputs({**GOOD, field: value})
    assert fragment in exc.value.errors[field]


def test_warning_above_official_scale(fake_predictor):
    _, warnings = fake_predictor.validate_inputs({**GOOD, "aqi": 650})
    assert len(warnings) == 1 and "above 500" in warnings[0]


MODEL_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (MODEL_DIR / "aqi_model.pkl").exists(), reason="model file not present")
def test_real_model_loads_and_predicts():
    p = AQIPredictor.load(MODEL_DIR)
    assert len(p.feature_columns) == 38 and len(p.cities) == 26
    r = p.predict(GOOD)
    assert r["category"] in CATEGORY_ORDER
