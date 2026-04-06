"""
main.py — EPL match outcome prediction pipeline.
"""
import os
import joblib
from src.data_loader import load_data
from src.feature_engineering import preprocess_features
from src.ttsplit import split_data
from src.tuning import tune_xgboost, tune_lightgbm, tune_random_forest
from src.evaluate import evaluate_model, find_best_draw_threshold


def main():
    os.makedirs("models", exist_ok=True)
    df = load_data("data/raw/epl_final.csv")
    df = preprocess_features(df)
    
    X_train, X_test, y_train, y_test = split_data(df)
    joblib.dump(X_train.columns.tolist(), "models/feature_columns.pkl")
    print(f"Train size : {len(X_train):,}")
    print(f"Test size  : {len(X_test):,}")
    print(f"Features   : {X_train.shape[1]}")
    print(f"\nClass distribution (train):\n{y_train.value_counts().sort_index()}")
    print(f"\nClass distribution (test):\n{y_test.value_counts().sort_index()}")

    results = {}

    # ── XGBoost ──────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("XGBoost")
    print("="*55)
    xgb_model = tune_xgboost(X_train, y_train)
    best_t_xgb = find_best_draw_threshold(xgb_model, X_test, y_test)
    # Save model
    joblib.dump(xgb_model, "models/xgb_model.pkl")

    # Save threshold
    joblib.dump(best_t_xgb, "models/xgb_draw_threshold.pkl")
    results["XGBoost"] = evaluate_model(xgb_model, X_test, y_test,
                                        draw_threshold=best_t_xgb)

    # ── LightGBM ─────────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("LightGBM")
    print("="*55)
    lgbm_model = tune_lightgbm(X_train, y_train)
    best_t_lgbm = find_best_draw_threshold(lgbm_model, X_test, y_test)
    joblib.dump(lgbm_model, "models/lgbm_model.pkl")
    joblib.dump(best_t_lgbm, "models/lgbm_draw_threshold.pkl")
    results["LightGBM"] = evaluate_model(lgbm_model, X_test, y_test,draw_threshold=best_t_lgbm)

    # ── Random Forest ─────────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("Random Forest")
    print("="*55)
    rf_model = tune_random_forest(X_train, y_train)
    best_t_rf = find_best_draw_threshold(rf_model, X_test, y_test)
    joblib.dump(rf_model, "models/rf_model.pkl")
    joblib.dump(best_t_rf, "models/rf_draw_threshold.pkl")
    results["RandomForest"] = evaluate_model(rf_model, X_test, y_test,
                                             draw_threshold=best_t_rf)

    # ── Final comparison ──────────────────────────────────────────────────────
    print("\n" + "="*55)
    print("Final model comparison")
    print("="*55)
    print(f"{'Model':<15} {'Accuracy':>10} {'F1-macro':>10}")
    print("-"*37)
    for name, r in results.items():
        print(f"{name:<15} {r['accuracy_adjusted']:>10.4f} {r['f1_macro_adjusted']:>10.4f}")


if __name__ == "__main__":
    main()