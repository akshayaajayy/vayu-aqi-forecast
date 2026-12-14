"""
AQI Forecast - Indian Cities
Flask web app that serves next-day AQI *category* predictions from a
pre-trained class-weighted Random Forest pipeline.

Run:  python app.py      then open  http://127.0.0.1:5000
"""

import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from data_service import DataLoadError, HistoricalData
from predictor import CATEGORY_INFO, CATEGORY_ORDER, AQIPredictor, ModelLoadError, ValidationError

BASE_DIR = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("aqi_app")

app = Flask(__name__)

# Reported on the held-out test set (from the project's evaluation).
MODEL_INFO = {
    "name": "Class-weighted Random Forest",
    "accuracy": "76.67%",
    "macro_f1": "70.03%",
}

# ----- Load everything ONCE at startup. Nothing is trained or refitted here. -----
predictor = None
model_error = None
try:
    predictor = AQIPredictor.load(BASE_DIR)
    log.info("Loaded model from %s (%d features, %d cities)",
             predictor.source, len(predictor.feature_columns), len(predictor.cities))
except ModelLoadError as exc:
    model_error = str(exc)
    log.error("Model not loaded: %s", exc)
except Exception as exc:  # unexpected unpickling problems etc.
    model_error = f"Unexpected error while loading the model: {exc}"
    log.exception("Model not loaded")

history = None
data_error = None
try:
    history = HistoricalData.load(BASE_DIR / "aqi_cleaned.csv")
    log.info("Loaded %d historical rows", len(history.df))
except DataLoadError as exc:
    data_error = str(exc)
    log.warning("Historical data not loaded: %s", exc)


# ------------------------------------------------------------------ pages
@app.route("/")
def index():
    config = {
        "categories": [
            {"name": n, "color": CATEGORY_INFO[n]["color"], "range": CATEGORY_INFO[n]["range"]}
            for n in CATEGORY_ORDER
        ],
        "historyAvailable": history is not None,
        "historyCities": history.cities if history else [],
    }
    return render_template(
        "index.html",
        cities=predictor.cities if predictor else [],
        categories=config["categories"],
        model_info=MODEL_INFO,
        model_error=model_error,
        data_error=data_error,
        config=config,
    )


# -------------------------------------------------------------------- API
@app.post("/api/predict")
def api_predict():
    if predictor is None:
        return jsonify(ok=False, error=f"The model is not available. {model_error}"), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(ok=False, error="Send the form values as JSON."), 400

    try:
        result = predictor.predict(payload)
    except ValidationError as exc:
        return jsonify(ok=False, error="Please correct the highlighted fields.", errors=exc.errors), 422
    except Exception:
        log.exception("Prediction failed")
        return jsonify(ok=False, error="The prediction could not be completed. Check your inputs and try again."), 500
    return jsonify(ok=True, result=result)


@app.get("/api/dashboard")
def api_dashboard():
    if history is None:
        return jsonify(available=False, error=data_error), 200
    try:
        return jsonify(history.dashboard(request.args.get("city", "All")))
    except KeyError:
        return jsonify(available=True, error="City not found in the historical data."), 404
    except Exception:
        log.exception("Dashboard build failed")
        return jsonify(available=True, error="Could not build the charts."), 500


@app.get("/health")
def health():
    return jsonify(model_loaded=predictor is not None, data_loaded=history is not None)


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error="Not found."), 404
    return render_template("index.html", cities=predictor.cities if predictor else [],
                           categories=[], model_info=MODEL_INFO, model_error=model_error,
                           data_error=data_error, config={"categories": [], "historyAvailable": False,
                                                          "historyCities": []}), 404


if __name__ == "__main__":
    # debug=False avoids the auto-reloader loading the ~100 MB model twice.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
