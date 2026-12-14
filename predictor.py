"""
Prediction logic for the AQI Forecast app.

This module only LOADS and USES the trained Random Forest pipeline. It never
trains, refits or replaces the model. It is independent of Flask so it can be
tested on its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Display order (least to most severe). scikit-learn's `classes_` is
# alphabetical, so probabilities are always mapped by NAME, never by position.
CATEGORY_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# CPCB (India) National AQI bands, used for display and explanations only.
CATEGORY_INFO = {
    "Good": {
        "range": "0-50",
        "color": "#1b9e4b",
        "text": "Minimal impact. Air quality is considered good and outdoor activity is generally fine.",
    },
    "Satisfactory": {
        "range": "51-100",
        "color": "#7cb518",
        "text": "May cause minor breathing discomfort to very sensitive people.",
    },
    "Moderate": {
        "range": "101-200",
        "color": "#e0b000",
        "text": "May cause breathing discomfort to people with lung disease, asthma or heart disease.",
    },
    "Poor": {
        "range": "201-300",
        "color": "#ef7d00",
        "text": "May cause breathing discomfort to most people on prolonged exposure.",
    },
    "Very Poor": {
        "range": "301-400",
        "color": "#d62f2f",
        "text": "May cause respiratory illness on prolonged exposure. Limit outdoor exertion.",
    },
    "Severe": {
        "range": "401-500",
        "color": "#7a0f1f",
        "text": "Affects healthy people and seriously affects those with existing conditions. Avoid outdoor activity.",
    },
}

# Names of the numeric input fields -> model feature columns.
INPUT_FIELDS = {
    "aqi": ("AQI", "Current AQI"),
    "lag1": ("AQI_lag_1", "AQI lag 1"),
    "lag2": ("AQI_lag_2", "AQI lag 2"),
    "lag3": ("AQI_lag_3", "AQI lag 3"),
    "lag7": ("AQI_lag_7", "AQI lag 7"),
    "roll3": ("AQI_rolling_3", "3-day rolling average"),
    "roll7": ("AQI_rolling_7", "7-day rolling average"),
}
SEASONAL_FEATURES = ["Month", "DayOfWeek", "DayOfYear", "Month_sin", "Month_cos"]

MAX_AQI = 2500.0          # sanity ceiling; the official scale stops at 500
OFFICIAL_SCALE_MAX = 500.0


class ModelLoadError(RuntimeError):
    """Raised when the model or its metadata cannot be loaded or validated."""


class ValidationError(ValueError):
    """Raised for bad user input. `errors` maps field name -> message."""

    def __init__(self, errors: dict[str, str]):
        super().__init__("; ".join(errors.values()))
        self.errors = errors


@dataclass
class AQIPredictor:
    model: object
    feature_columns: list[str]
    cities: list[str]
    classes: list[str]
    source: str

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, base_dir: Path) -> "AQIPredictor":
        """
        Load the saved pipeline and metadata. Supported layouts:
          1. aqi_model.joblib + model_metadata.joblib   (separate files)
          2. a single bundle file (aqi_model.joblib or aqi_model.pkl) that is a
             dict with keys 'model', 'feature_columns' and 'cities'
        """
        base_dir = Path(base_dir)
        model_path = next(
            (p for p in (base_dir / "aqi_model.joblib", base_dir / "aqi_model.pkl") if p.exists()),
            None,
        )
        if model_path is None:
            raise ModelLoadError(
                "Model file not found. Place aqi_model.joblib (or aqi_model.pkl) in the project folder."
            )

        try:
            obj = joblib.load(model_path)
        except Exception as exc:  # corrupt file, version mismatch, missing libs
            raise ModelLoadError(f"Could not read {model_path.name}: {exc}") from exc

        meta: dict = {}
        if isinstance(obj, dict) and "model" in obj:          # bundle
            model, meta = obj["model"], obj
        else:
            model = obj

        meta_path = base_dir / "model_metadata.joblib"
        if meta_path.exists():
            try:
                loaded = joblib.load(meta_path)
            except Exception as exc:
                raise ModelLoadError(f"Could not read {meta_path.name}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ModelLoadError("model_metadata.joblib must contain a dict.")
            meta = {**meta, **loaded}

        feature_columns = meta.get("feature_columns") or meta.get("feature_cols") or meta.get("features")
        cities = meta.get("cities")
        if not feature_columns or not cities:
            raise ModelLoadError(
                "Metadata must provide 'feature_columns' and 'cities'. "
                "Provide model_metadata.joblib or use a bundle file containing them."
            )
        if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
            raise ModelLoadError("Loaded model has no predict()/predict_proba().")

        classes = [str(c) for c in getattr(model, "classes_", [])]
        if not classes:
            raise ModelLoadError("Loaded model does not expose classes_.")

        predictor = cls(
            model=model,
            feature_columns=list(feature_columns),
            cities=sorted(str(c) for c in cities),
            classes=classes,
            source=model_path.name,
        )
        predictor._validate()
        return predictor

    def _validate(self) -> None:
        """Fail fast if metadata and model disagree about the features."""
        # 1. The fitted pipeline remembers the column names/order it was trained on.
        trained = None
        for step in getattr(self.model, "named_steps", {}).values():
            trained = getattr(step, "feature_names_in_", None)
            if trained is not None:
                break
        if trained is not None and list(trained) != self.feature_columns:
            raise ModelLoadError(
                "feature_columns in the metadata differ from the columns the model was trained on."
            )

        # 2. Every expected base feature must exist.
        base = [c for c, _ in INPUT_FIELDS.values()] + SEASONAL_FEATURES
        missing = [c for c in base if c not in self.feature_columns]
        if missing:
            raise ModelLoadError(f"feature_columns is missing expected features: {missing}")

        # 3. City columns must correspond one-to-one with the supported cities.
        city_cols = {c for c in self.feature_columns if c.startswith("City_")}
        expected = {f"City_{c}" for c in self.cities}
        if city_cols != expected:
            raise ModelLoadError("City one-hot columns do not match the list of supported cities.")

        # 4. Model must predict the six known categories.
        if set(self.classes) != set(CATEGORY_ORDER):
            raise ModelLoadError(f"Unexpected model classes: {self.classes}")

    # -------------------------------------------------------------- validate
    def validate_inputs(self, payload: dict) -> tuple[dict, list[str]]:
        """Return (clean_values, warnings). Raises ValidationError on bad input."""
        errors: dict[str, str] = {}
        warnings: list[str] = []
        clean: dict = {}

        city = str(payload.get("city", "")).strip()
        if not city:
            errors["city"] = "Select a city."
        elif city not in self.cities:
            errors["city"] = f"'{city}' is not supported by the trained model."
        clean["city"] = city

        raw_date = str(payload.get("date", "")).strip()
        if not raw_date:
            errors["date"] = "Select a date."
        else:
            try:
                clean["date"] = datetime.strptime(raw_date, "%Y-%m-%d").date()
            except ValueError:
                errors["date"] = "Enter a valid date."

        for field, (_, label) in INPUT_FIELDS.items():
            raw = payload.get(field)
            if raw is None or str(raw).strip() == "":
                errors[field] = f"{label} is required. Missing values are not estimated."
                continue
            try:
                value = float(str(raw).strip())
            except ValueError:
                errors[field] = f"{label} must be a number."
                continue
            if not math.isfinite(value):
                errors[field] = f"{label} must be a finite number."
            elif value < 0:
                errors[field] = f"{label} cannot be negative."
            elif value > MAX_AQI:
                errors[field] = f"{label} is unrealistically high (maximum accepted is {MAX_AQI:.0f})."
            else:
                clean[field] = value
                if value > OFFICIAL_SCALE_MAX:
                    warnings.append(
                        f"{label} ({value:g}) is above 500, the top of the official AQI scale. "
                        "The model may be less reliable for such values."
                    )

        if errors:
            raise ValidationError(errors)
        return clean, sorted(set(warnings), key=warnings.index)

    # --------------------------------------------------------------- features
    @staticmethod
    def seasonal_features(d: date) -> dict:
        month = d.month
        return {
            "Month": month,
            "DayOfWeek": d.weekday(),                 # Monday=0 (pandas convention)
            "DayOfYear": d.timetuple().tm_yday,
            "Month_sin": float(np.sin(2 * np.pi * month / 12)),
            "Month_cos": float(np.cos(2 * np.pi * month / 12)),
        }

    def build_features(self, clean: dict) -> pd.DataFrame:
        """One-row DataFrame with exactly the training columns, in training order."""
        row = {col: 0.0 for col in self.feature_columns}
        for field, (column, _) in INPUT_FIELDS.items():
            row[column] = clean[field]
        row.update(self.seasonal_features(clean["date"]))
        row[f"City_{clean['city']}"] = 1.0

        frame = pd.DataFrame([row]).reindex(columns=self.feature_columns)
        if list(frame.columns) != self.feature_columns or frame.isna().any().any():
            raise RuntimeError("Feature construction failed the column alignment check.")
        return frame.astype(float)

    # ---------------------------------------------------------------- predict
    def predict(self, payload: dict) -> dict:
        clean, warnings = self.validate_inputs(payload)
        X = self.build_features(clean)

        label = str(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        by_name = {name: float(p) for name, p in zip(self.classes, proba)}

        probabilities = [
            {
                "category": name,
                "probability": by_name[name],
                "color": CATEGORY_INFO[name]["color"],
            }
            for name in CATEGORY_ORDER
        ]
        info = CATEGORY_INFO[label]
        return {
            "category": label,
            "color": info["color"],
            "aqi_range": info["range"],
            "explanation": info["text"],
            "confidence": by_name[label],
            "probabilities": probabilities,
            "city": clean["city"],
            "input_date": clean["date"].isoformat(),
            "forecast_date": (clean["date"] + timedelta(days=1)).isoformat(),
            "warnings": warnings,
        }
