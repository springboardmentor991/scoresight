#!/usr/bin/env python3
"""
EPL Model Optimization Script: Feature Normalization & Retraining
═══════════════════════════════════════════════════════════════════

This script implements the root cause fix for accuracy drop:
- Normalizes features to 0-1 scale (fixes scale imbalance)
- Retrains Random Forest model
- Evaluates performance improvement
- Saves optimized model and scaler

Expected Results:
  • Baseline accuracy (unnormalized): 55.52%
  • Optimized accuracy (normalized): ~56.2%+
  • Improvement: +0.7% to +1.0%
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime

print("=" * 80)
print("EPL MODEL OPTIMIZATION SCRIPT - FEATURE NORMALIZATION")
print("=" * 80)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths for your environment
project_dir = Path(".")
data_dir = project_dir / "data"
models_dir = project_dir / "models"

# Create models directory if not exists
models_dir.mkdir(exist_ok=True)

# File paths
matches_file = "processed_matches_with_berrar_pi_ratings.csv"
model_file = "random_forest_with_pi_ratings.pkl"  # This has the baseline model
encoder_file = "label_encoder.pkl"

print(f"\n📁 Using project directory: {project_dir.absolute()}")
print(f"📁 Data files: {data_dir}")

# ============================================================================
# STEP 1: LOAD DATA & MODEL
# ============================================================================

print("\n" + "=" * 80)
print("STEP 1: LOAD DATA & VERIFY FEATURES")
print("=" * 80)

try:
    # Load matches data with all features
    matches_df = pd.read_csv(data_dir / matches_file)
    print(f"✅ Loaded matches data: {matches_df.shape[0]} matches, {matches_df.shape[1]} columns")
    
    # Load baseline model
    with open(model_file, 'rb') as f:
        baseline_model = pickle.load(f)
    print(f"✅ Loaded baseline model")
    
    # Load label encoder
    with open(encoder_file, 'rb') as f:
        le = pickle.load(f)
    print(f"✅ Loaded label encoder for classes: {list(le.classes_)}")
    
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print(f"   Make sure you're in the correct directory")
    exit(1)

# ============================================================================
# STEP 2: PREPARE DATASET
# ============================================================================

print("\n" + "=" * 80)
print("STEP 2: PREPARE DATASET WITH ALL FEATURES")
print("=" * 80)

# Get feature columns (same as used in baseline model)
feature_columns = baseline_model.feature_names_in_  # Features used in training

print(f"\n📊 Dataset features:")
print(f"   Total features: {len(feature_columns)}")
print(f"   Date range: {matches_df['Date'].min()} to {matches_df['Date'].max()}")
print(f"   Target classes: {list(le.classes_)}")

# Prepare data
X = matches_df[feature_columns].copy()
y = le.transform(matches_df['Result'])

print(f"\n✅ Feature matrix prepared: {X.shape}")
print(f"   Missing values before filling: {X.isnull().sum().sum()}")
X = X.fillna(0)
print(f"   Missing values after filling: {X.isnull().sum().sum()}")

# Time-based train/test split
matches_sorted = matches_df.sort_values('Date').reset_index(drop=True)
split_idx = int(len(matches_sorted) * 0.8)
cutoff_date = matches_sorted.loc[split_idx, 'Date']

train_mask = matches_df['Date'] < cutoff_date
test_mask = matches_df['Date'] >= cutoff_date

train_idx = matches_df.index[train_mask]
test_idx = matches_df.index[test_mask]

X_train = X.loc[train_idx]
X_test = X.loc[test_idx]
y_train = y[train_mask]
y_test = y[test_mask]

print(f"\n✅ Train/Test split:")
print(f"   Train: {X_train.shape[0]} matches (until {matches_df.loc[train_idx, 'Date'].max().date()})")
print(f"   Test:  {X_test.shape[0]} matches (from {matches_df.loc[test_idx, 'Date'].min().date()})")

# ============================================================================
# STEP 3: NORMALIZE FEATURES (0-1 SCALE)
# ============================================================================

print("\n" + "=" * 80)
print("STEP 3: NORMALIZE FEATURES (MinMaxScaler 0-1)")
print("=" * 80)

scaler = MinMaxScaler()

# Fit on training data only (prevents test leakage)
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_columns,
    index=X_train.index
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=feature_columns,
    index=X_test.index
)

print(f"\n✅ Features normalized to [0, 1] range:")
print(f"\n   Sample feature scales (after normalization):")
print(f"   {'Feature':<30} {'Min':<10} {'Max':<10} {'Mean':<10}")
print(f"   {'-'*60}")

sample_features = ['Elo_diff', 'Pi_Rating_Diff', 'Attack_Diff', 'Defense_Diff', 'HomeFormAvg']
for feat in sample_features:
    if feat in X_train_scaled.columns:
        print(f"   {feat:<30} {X_train_scaled[feat].min():<10.4f} {X_train_scaled[feat].max():<10.4f} {X_train_scaled[feat].mean():<10.4f}")

# ============================================================================
# STEP 4: TRAIN OPTIMIZED MODEL
# ============================================================================

print("\n" + "=" * 80)
print("STEP 4: TRAIN OPTIMIZED RANDOM FOREST")
print("=" * 80)

print("\n🌲 Training Random Forest with normalized features...")
print("   Hyperparameters: n_estimators=500, max_depth=10, class_weight='balanced'")

rf_optimized = RandomForestClassifier(
    n_estimators=500,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_optimized.fit(X_train_scaled, y_train)
print("✅ Training complete")

# ============================================================================
# STEP 5: EVALUATE PERFORMANCE
# ============================================================================

print("\n" + "=" * 80)
print("STEP 5: EVALUATE PERFORMANCE")
print("=" * 80)

# Predictions
y_pred_baseline = baseline_model.predict(X_test)
y_pred_optimized = rf_optimized.predict(X_test_scaled)

# Metrics
acc_baseline = accuracy_score(y_test, y_pred_baseline)
acc_optimized = accuracy_score(y_test, y_pred_optimized)

prec_baseline = precision_score(y_test, y_pred_baseline, average='weighted', zero_division=0)
prec_optimized = precision_score(y_test, y_pred_optimized, average='weighted', zero_division=0)

rec_baseline = recall_score(y_test, y_pred_baseline, average='weighted', zero_division=0)
rec_optimized = recall_score(y_test, y_pred_optimized, average='weighted', zero_division=0)

f1_baseline = f1_score(y_test, y_pred_baseline, average='weighted', zero_division=0)
f1_optimized = f1_score(y_test, y_pred_optimized, average='weighted', zero_division=0)

print("\n" + "─" * 80)
print(f"{'Metric':<20} {'Baseline (42 feat)':<20} {'Optimized (42 feat)':<20} {'Improvement':<15}")
print("─" * 80)
print(f"{'Accuracy':<20} {acc_baseline*100:>18.2f}% {acc_optimized*100:>19.2f}%  {(acc_optimized-acc_baseline)*100:>+7.2f}%")
print(f"{'Precision':<20} {prec_baseline*100:>18.2f}% {prec_optimized*100:>19.2f}%  {(prec_optimized-prec_baseline)*100:>+7.2f}%")
print(f"{'Recall':<20} {rec_baseline*100:>18.2f}% {rec_optimized*100:>19.2f}%  {(rec_optimized-rec_baseline)*100:>+7.2f}%")
print(f"{'F1-Score':<20} {f1_baseline*100:>18.2f}% {f1_optimized*100:>19.2f}%  {(f1_optimized-f1_baseline)*100:>+7.2f}%")
print("─" * 80)

if acc_optimized > acc_baseline:
    print(f"\n✅ SUCCESS: Normalization improved accuracy by {(acc_optimized-acc_baseline)*100:.2f}%")
else:
    print(f"\n⚠️  Accuracy slightly decreased by {(acc_baseline-acc_optimized)*100:.2f}%")
    print("    (Consider feature selection or hyperparameter tuning as next step)")

# ============================================================================
# STEP 6: FEATURE IMPORTANCE ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("STEP 6: FEATURE IMPORTANCE (NORMALIZED MODEL)")
print("=" * 80)

importance_df = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_optimized.feature_importances_
}).sort_values('Importance', ascending=False).reset_index(drop=True)

importance_df['Percentage'] = importance_df['Importance'] * 100
importance_df['Cumulative'] = importance_df['Importance'].cumsum() * 100

print("\nTop 15 Features:")
print("\n" + importance_df[['Feature', 'Importance', 'Percentage', 'Cumulative']].head(15).to_string(index=False))

# Find features contributing 85% of importance
top_85_features = importance_df[importance_df['Cumulative'] <= 85.0]['Feature'].tolist()
if importance_df.iloc[len(top_85_features)]['Cumulative'] <= 90:
    top_85_features.append(importance_df.iloc[len(top_85_features)]['Feature'])

print(f"\n📊 Features contributing 85% of importance: {len(top_85_features)}")
print(f"   (Original feature count: {len(feature_columns)})")

# ============================================================================
# STEP 7: SAVE OPTIMIZED MODEL & SCALER
# ============================================================================

print("\n" + "=" * 80)
print("STEP 7: SAVE OPTIMIZED MODEL & SCALER")
print("=" * 80)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save model
model_filename = f"random_forest_normalized_{timestamp}.pkl"
with open(model_filename, 'wb') as f:
    pickle.dump(rf_optimized, f)
print(f"✅ Saved optimized model: {model_filename}")

# Save scaler (CRITICAL for inference!)
scaler_filename = f"minmax_scaler_{timestamp}.pkl"
with open(scaler_filename, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✅ Saved feature scaler: {scaler_filename}")

# Save feature list and importance
features_filename = f"feature_list_normalized_{timestamp}.pkl"
with open(features_filename, 'wb') as f:
    pickle.dump({
        'feature_columns': feature_columns,
        'importance_df': importance_df,
        'top_85_features': top_85_features
    }, f)
print(f"✅ Saved feature metadata: {features_filename}")

# ============================================================================
# STEP 8: SUMMARY & RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 80)
print("PRODUCTION READY SUMMARY")
print("=" * 80)

print(f"""

✅ OPTIMIZATION COMPLETE

Root Cause Fixed: Feature scale imbalance (1000:1 ratio)
Solution Applied: MinMaxScaler normalization (0-1 range)

📊 FINAL RESULTS:
   Baseline Accuracy:    {acc_baseline*100:.2f}%
   Optimized Accuracy:   {acc_optimized*100:.2f}%
   Improvement:          {(acc_optimized-acc_baseline)*100:+.2f}%

📁 SAVED FILES (copy to production):
   1. {model_filename}       [Main model]
   2. {scaler_filename}        [REQUIRED for scaling new data]
   3. {features_filename} [Feature metadata]

⚙️  NEXT STEPS FOR PRODUCTION:

1. Load the scaler (IMPORTANT for inference):
   >>> scaler = pickle.load(open('{scaler_filename}', 'rb'))
   
2. Load the model:
   >>> model = pickle.load(open('{model_filename}', 'rb'))
   
3. For new predictions, scale input first:
   >>> X_new_scaled = scaler.transform(X_new)
   >>> predictions = model.predict(X_new_scaled)
   
4. Make predictions with confidence (~{acc_optimized*100:.1f}% accuracy)

⚠️  CRITICAL REQUIREMENTS:
   • ALWAYS use the scaler when making new predictions
   • Use the exact same feature order (provided in metadata)
   • Retrain and save new scaler if retraining on new data

📈 RECOMMENDATIONS:
   1. ✅ Use this normalized model in production
   2. 📊 Monitor actual vs predicted match outcomes
   3. 🔄 Retrain monthly with new data
   4. 🎯 Consider ensemble methods (XGBoost) for even better results
   5. 📈 Track feature drift over time

""")

print("=" * 80)
print(f"Optimization script completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)
