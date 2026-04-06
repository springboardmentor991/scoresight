"""
tuning.py

Key fixes:
1. TimeSeriesSplit instead of KFold (no temporal leakage in CV)
2. f1_macro as scoring metric — penalises ignoring draws equally to ignoring wins
3. class_weight handling passed in from outside so each model gets correct weights
4. scale_pos_weight removed (binary-only XGBoost param — wrong for 3-class)
5. XGBoost uses sample_weight per-row via fit_params for class balancing
"""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def _tscv(n_splits=5):
    return TimeSeriesSplit(n_splits=n_splits)


# ── XGBoost ──────────────────────────────────────────────────────────────────
# XGBoost has no native class_weight param for multiclass.
# Fix: pass sample_weight via fit_params in RandomizedSearchCV.

XGB_PARAM_DIST = {
    "n_estimators":     [300, 500, 700],
    "max_depth":        [3, 4, 5, 6],
    "learning_rate":    [0.01, 0.03, 0.05, 0.1],
    "subsample":        [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_weight": [1, 3, 5],
    "gamma":            [0, 0.1, 0.3],
}


def tune_xgboost(X_train, y_train, n_iter=30, n_splits=5, random_state=42):
    # Compute per-sample weights so minority class (draw=1) gets equal attention
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    search = RandomizedSearchCV(
        estimator=XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        param_distributions=XGB_PARAM_DIST,
        n_iter=n_iter,
        cv=_tscv(n_splits),
        scoring="f1_macro",          # FIX: penalises ignoring draws equally
        random_state=random_state,
        n_jobs=1,                    # outer loop single-threaded (inner uses n_jobs=-1)
        verbose=1,
        refit=True,
    )
    # Pass sample weights through fit_params
    search.fit(X_train, y_train, sample_weight=sample_weights)
    print(f"[XGB] Best CV f1_macro : {search.best_score_:.4f}")
    print(f"[XGB] Best params      : {search.best_params_}")
    return search.best_estimator_


# ── LightGBM ─────────────────────────────────────────────────────────────────

LGBM_PARAM_DIST = {
    "n_estimators":      [300, 500, 700],
    "max_depth":         [4, 5, 6, 8],
    "num_leaves":        [15, 31, 63],
    "learning_rate":     [0.01, 0.03, 0.05, 0.1],
    "subsample":         [0.7, 0.8, 0.9],
    "colsample_bytree":  [0.7, 0.8, 0.9],
    "min_child_samples": [10, 20, 30],
}


def tune_lightgbm(X_train, y_train, n_iter=30, n_splits=5, random_state=42):
    search = RandomizedSearchCV(
        estimator=LGBMClassifier(
            objective="multiclass",
            num_class=3,
            class_weight="balanced",   # LightGBM supports this natively
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
        param_distributions=LGBM_PARAM_DIST,
        n_iter=n_iter,
        cv=_tscv(n_splits),
        scoring="f1_macro",
        random_state=random_state,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"[LGBM] Best CV f1_macro : {search.best_score_:.4f}")
    print(f"[LGBM] Best params      : {search.best_params_}")
    return search.best_estimator_


# ── Random Forest ────────────────────────────────────────────────────────────

RF_PARAM_DIST = {
    "n_estimators":     [200, 300, 500],
    "max_depth":        [4, 6, 8, 10, None],
    "min_samples_leaf": [3, 5, 10, 15],
    "max_features":     ["sqrt", "log2", 0.5],
}


def tune_random_forest(X_train, y_train, n_iter=30, n_splits=5, random_state=42):
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            class_weight="balanced",   # RF supports this natively
            random_state=random_state,
            n_jobs=-1,
        ),
        param_distributions=RF_PARAM_DIST,
        n_iter=n_iter,
        cv=_tscv(n_splits),
        scoring="f1_macro",
        random_state=random_state,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"[RF] Best CV f1_macro : {search.best_score_:.4f}")
    print(f"[RF] Best params      : {search.best_params_}")
    return search.best_estimator_