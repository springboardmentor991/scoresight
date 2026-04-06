import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Configuration
st.set_page_config(page_title="⚽ Match Predictor", layout="wide")
st.title("⚽ EPL Match Outcome Predictor")
st.markdown("Predict Home Win / Draw / Away Win using ML models")

# 2. Load Models (Fixed Indentation & Syntax)
@st.cache_resource
def load_models():
    # Ensure these files exist in your 'models/' directory
    models = {
        "XGBoost": joblib.load("models/xgb_model.pkl"),
        "LightGBM": joblib.load("models/lgbm_model.pkl"),
        "RandomForest": joblib.load("models/rf_model.pkl"),
    }
    thresholds = {
        "XGBoost": joblib.load("models/xgb_draw_threshold.pkl"),
        "LightGBM": joblib.load("models/lgbm_draw_threshold.pkl"),
        "RandomForest": joblib.load("models/rf_draw_threshold.pkl"),
    }
    
    feature_cols = joblib.load("models/feature_columns.pkl")
    return models, thresholds, feature_cols

# Initialize models
try:
    models, thresholds, feature_cols = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}. Check if the 'models/' folder contains the .pkl files.")
    st.stop()

# 3. Sidebar: Model Selection
st.sidebar.header("⚙️ Settings")
model_name = st.sidebar.selectbox("Select Model", list(models.keys()))
model = models[model_name]
draw_threshold = thresholds[model_name]
st.sidebar.info(f"Current Model Draw threshold: **{draw_threshold:.2f}**")

# 4. Feature Inputs (Fixed Column Nesting)
st.subheader("📊 Match Features Input")
col1, col2 = st.columns(2)

with col1:
    ELO_diff = st.number_input("ELO Difference", value=0.0)
    FormDiff = st.number_input("Form Difference", value=0.0)
    WinRateDiff = st.number_input("Win Rate Difference", value=0.0)
    AvgGDDiff = st.number_input("Avg Goal Diff", value=0.0)
    HomeAttack_vs_AwayDefense = st.number_input("Home Attack vs Away Defense", value=0.0)
    ShotAccuracyDiff = st.number_input("Shot Accuracy Diff", value=0.0)
    PointsDiff = st.number_input("Points Difference", value=0.0)

with col2:
    AwayAttack_vs_HomeDefense = st.number_input("Away Attack vs Home Defense", value=0.0)
    RestDiff = st.number_input("Rest Days Diff", value=0.0)
    CombinedDrawRate = st.number_input("Combined Draw Rate", value=0.5)
    AbsELODiff = st.number_input("Absolute ELO Diff", value=10.0)
    AbsFormDiff = st.number_input("Absolute Form Diff", value=0.5)
    AbsAvgGDDiff = st.number_input("Absolute GD Diff", value=0.5)

# 5. Create Input DataFrame
input_dict = {
    "ELO_diff": ELO_diff,
    "FormDiff": FormDiff,
    "WinRateDiff": WinRateDiff,
    "AvgGDDiff": AvgGDDiff,
    "HomeAttack_vs_AwayDefense": HomeAttack_vs_AwayDefense,
    "AwayAttack_vs_HomeDefense": AwayAttack_vs_HomeDefense,
    "ShotAccuracyDiff": ShotAccuracyDiff,
    "PointsDiff": PointsDiff,
    "RestDiff": RestDiff,
    "CombinedDrawRate": CombinedDrawRate,
    "AbsELODiff": AbsELODiff,
    "AbsFormDiff": AbsFormDiff,
    "AbsAvgGDDiff": AbsAvgGDDiff,
}

# Ensure all features required by the model exist in the input
for col in feature_cols:
    if col not in input_dict:
        input_dict[col] = 0

# Sort columns to match the model's training order
input_df = pd.DataFrame([input_dict])[feature_cols]

# 6. Prediction Logic
if st.button("🔮 Predict Match Outcome"):
    # Predict probabilities
    probs = model.predict_proba(input_df)[0]
    
    # Standard order usually: [Away, Draw, Home]
    away_prob = probs[0]
    draw_prob = probs[1]
    home_prob = probs[2]
    
    # Initial prediction based on highest probability
    pred = np.argmax(probs)
    
    # Smart draw adjustment (Logic: if draw prob exceeds threshold, force Draw prediction)
    if draw_prob >= draw_threshold:
        pred = 1

    labels = ["Away Win", "Draw", "Home Win"]
    
    # Results Display
    st.divider()
    st.subheader("📢 Prediction")
    st.success(f"### Result: **{labels[pred]}**")
    
    # Probabilities Table/Columns
    st.subheader("📊 Probabilities")
    p_col1, p_col2, p_col3 = st.columns(3)
    p_col1.metric("Away Win", f"{away_prob:.2%}")
    p_col2.metric("Draw", f"{draw_prob:.2%}")
    p_col3.metric("Home Win", f"{home_prob:.2%}")
    
    # Chart
    chart_data = pd.DataFrame({
        "Outcome": ["Away", "Draw", "Home"],
        "Probability": [away_prob, draw_prob, home_prob]
    }).set_index("Outcome")
    
    st.bar_chart(chart_data)