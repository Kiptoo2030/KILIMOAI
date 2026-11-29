# KILIMOAI Crop Recommendation System

KILIMOAI is a Flask web application that recommends a crop from soil nutrients and environmental conditions using a Random Forest model trained on `crop_recomendation.csv`.

## Requirements

- Python 3.9 or newer
- `pip`

## Run on Windows

Double-click `run.bat`, or run these commands from the project directory:

```powershell
python -m pip install -r requirements.txt
python train_model.py
python app.py
```

Open <http://127.0.0.1:5000> in a browser, register an account, and enter the seven farm measurements.

## Run manually

The trainer creates `models/crop_recommendation_model.pkl`. The Flask app stores users and recommendations in the local SQLite database `kilimoai.db`.

The model uses these input features:

- Nitrogen (N)
- Phosphorus (P)
- Potassium (K)
- Temperature
- Humidity
- Soil pH
- Rainfall

The disease detection page is a placeholder and is not part of the crop recommendation model.
