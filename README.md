# ML MODEL

Premier League match outcome prediction app built with Flask and a pre-trained scikit-learn/XGBoost pipeline. The web UI lets you enter match features, send them to the API, and receive a predicted result with confidence and class probabilities.

## What is included

- `app.py`: Flask app that serves the UI and prediction API
- `templates/index.html`: main page template
- `static/app.js`: client-side logic for loading feature names and requesting predictions
- `models/`: serialized model artifacts used at runtime
- `data/`: processed match data and intermediate feature datasets
- `scripts/`: Elo calculation scripts used for preprocessing
- `notebooks/`: training and experimentation notebook(s)

## Runtime requirements

The Flask app expects these files in `models/`:

- `feature_names.pkl`
- `label_encoder.pkl`
- `scaler.pkl`
- one or more `best_model_*.pkl` files

At startup, the app loads the latest `best_model_*.pkl` file by modification time.

## Local setup

1. Create and activate the virtual environment:

   ```bash
   .venv\\Scripts\\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   python app.py
   ```

4. Open the browser at `http://127.0.0.1:5000`.

## API

`GET /api/meta`

- Returns the available model names, feature names, and label classes

`POST /api/predict`

- Request body:

  ```json
  {
    "model_name": "XGBoost",
    "features": {
      "Home_Elo": 1500,
      "Away_Elo": 1500
    }
  }
  ```

- Response:

  ```json
  {
    "prediction": "Home Win",
    "confidence": 64.21,
    "class_probabilities": {
      "Home Win": 64.21,
      "Draw": 21.55,
      "Away Win": 14.24
    }
  }
  ```

## Data and preprocessing

- `data/processed_matches.csv` is the main processed dataset
- Elo and rating-derived datasets are stored alongside it in `data/`
- The preprocessing scripts in `scripts/` generate the rating-enhanced CSVs

## Notes

- The UI sends numeric feature values only; missing or unknown values default to `0`
- The current Flask backend scales inputs before calling the model, so `scaler.pkl` must stay in sync with the trained model artifacts
