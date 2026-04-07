from __future__ import annotations

from pathlib import Path
from typing import List

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__)

feature_names: List[str] = joblib.load(MODELS_DIR / "feature_names.pkl")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")

best_model_files = sorted(MODELS_DIR.glob("best_model_*.pkl"))
if not best_model_files:
    raise FileNotFoundError("No model artifact found matching models/best_model_*.pkl")
latest_model_file = max(best_model_files, key=lambda p: p.stat().st_mtime)
model = joblib.load(latest_model_file)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(
        {
            "models": ["XGBoost"],
            "feature_names": feature_names,
            "classes": list(label_encoder.classes_),
        }
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    features = payload.get("features", {})

    missing_or_bad: List[str] = []
    ordered_values: List[float] = []

    # Enforce model training feature order so inference shape remains stable.
    for feature in feature_names:
        raw_value = features.get(feature, 0)
        try:
            ordered_values.append(float(raw_value))
        except (TypeError, ValueError):
            missing_or_bad.append(feature)
            ordered_values.append(0.0)

    if missing_or_bad:
        return jsonify(
            {
                "error": "Some features are not valid numbers.",
                "invalid_features": missing_or_bad,
            }
        ), 400

    input_df = pd.DataFrame([ordered_values], columns=feature_names).astype(float)
    input_scaled = scaler.transform(input_df)

    prediction_index = int(model.predict(input_scaled)[0])
    prediction_label = str(label_encoder.classes_[prediction_index])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]
        class_probabilities = {
            str(label_encoder.classes_[i]): round(float(prob) * 100, 2)
            for i, prob in enumerate(probabilities)
        }
        confidence = class_probabilities[prediction_label]
    else:
        class_probabilities = {}
        confidence = None

    return jsonify(
        {
            "prediction": prediction_label,
            "confidence": confidence,
            "class_probabilities": class_probabilities,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
