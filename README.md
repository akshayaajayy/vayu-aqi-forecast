# AQI Forecast – Indian Cities

A Flask dashboard that predicts the **next day's AQI category** (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) for 26 Indian cities, using a pre-trained **class-weighted Random Forest** pipeline. It also shows interactive charts built from the historical dataset.

- Reported test performance of the model: **76.67% accuracy**, **70.03% macro F1-score**.
- The model predicts a category, not an exact AQI number.
- **This is not a live or real-time forecast.** It uses AQI values typed in by the user. Output is a machine learning estimate, not an official government AQI reading.

## Project structure

```
aqi_forecast_app/
├── app.py                  Flask routes (loads model and data once at startup)
├── predictor.py            Feature building, validation and model calls (no Flask code)
├── data_service.py         Reads aqi_cleaned.csv and prepares chart data
├── aqi_model.pkl           YOUR model file (see below)   <- you add this
├── aqi_cleaned.csv         YOUR cleaned dataset          <- you add this
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## 1. Place your files

Copy these into the project folder, next to `app.py`:

| File | Notes |
|------|-------|
| `aqi_model.pkl` **or** `aqi_model.joblib` | Your trained pipeline. The `.pkl` you uploaded is a dict with `model`, `feature_columns` and `cities`, which is supported directly. |
| `model_metadata.joblib` | Optional. Only needed if your model file does *not* already contain `feature_columns` and `cities`. If present, it takes priority. It must be a dict with `feature_columns` and `cities`. |
| `aqi_cleaned.csv` | Needs a date column, a `City` column and an `AQI` column (names are matched case-insensitively). An AQI category column (`AQI_Bucket` or similar) is used if present, otherwise categories are derived from AQI using the CPCB bands. |

Without `aqi_cleaned.csv` the prediction page still works and the charts section shows a message.

## 2. Install

Requires Python 3.9 to 3.13.

```bash
cd aqi_forecast_app
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

`scikit-learn` is pinned to **1.6.1** because that is the version the model was saved with.

## 3. Run

```bash
python app.py
```

Open <http://127.0.0.1:5000>. Check <http://127.0.0.1:5000/health> to confirm the model and data loaded. To use another port: `PORT=8000 python app.py` (macOS/Linux) or `set PORT=8000 && python app.py` (Windows cmd).

The page loads Bootstrap, Plotly and Google Fonts from CDNs, so an internet connection is needed in the browser.

## How predictions work

1. The form collects city, date, current AQI, lag 1/2/3/7 and 3/7-day rolling averages. Every field is required.
2. The server calculates `Month`, `DayOfWeek` (Monday = 0), `DayOfYear`, `Month_sin` and `Month_cos` (`sin/cos(2π·Month/12)`) from the date.
3. A one-row DataFrame is created with the saved `feature_columns` in the saved order. The selected city's `City_<name>` column is set to 1 and all other city columns to 0.
4. The loaded pipeline's `predict()` and `predict_proba()` are called. Probabilities are matched to categories by class name, not by position.
5. At startup the app checks that the saved `feature_columns` equal the column names stored inside the fitted pipeline, and refuses to start predicting if they differ.

The **date you pick is the date of the current AQI reading**. The result is the category for the following day. The model is never retrained, and no missing value is ever filled in by the app (the pipeline's own median imputer is part of your saved model).

Validation: negative, non-numeric, non-finite, blank and unrealistically large (> 2500) values are rejected. Values above 500 are accepted with a warning. Unsupported cities and invalid dates are rejected.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Red banner "model could not be loaded" | Make sure `aqi_model.pkl` or `aqi_model.joblib` is in the same folder as `app.py`, and read the message in the banner and terminal. |
| `InconsistentVersionWarning` or `AttributeError: ... '_fill_dtype'` | Your scikit-learn version differs from the training version. Run `pip install scikit-learn==1.6.1`. |
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt`. |
| "Metadata must provide 'feature_columns' and 'cities'" | Your model file is a bare pipeline. Add `model_metadata.joblib`. |
| "feature_columns ... differ from the columns the model was trained on" | The metadata does not belong to this model. Re-export both from the same training run. |
| Charts say historical data is unavailable | Add `aqi_cleaned.csv`, and check it has Date, City and AQI columns. |
| Charts or styling missing | The browser needs internet access for the CDN files. |
| `Address already in use` | Another program uses port 5000. Run with `PORT=5001 python app.py`. |
| Python 3.14 install fails | Use Python 3.12 or 3.13, since scikit-learn 1.6.1 has no wheels for newer versions. |

## Security note

`.pkl` and `.joblib` files can run code when loaded. Only load model files you created or trust.

## Limitations

- Predictions rely on manually supplied AQI values and historical training data, not live data.
- Rare categories (such as Good and Severe) are predicted less reliably than common ones, so check the probabilities.
- Only the cities in the training data are supported.
