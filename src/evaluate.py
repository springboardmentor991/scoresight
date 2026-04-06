"""
evaluate.py

Key additions:
1. Probability-based draw prediction — when model is unsure, predict draw
2. Per-class breakdown with explicit draw recall highlighted
3. f1_macro as primary metric (not accuracy)
4. Draw threshold tunable via draw_threshold parameter
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate_model(model, X_test, y_test, draw_threshold=0.28, verbose=True):
    """
    Parameters
    ----------
    draw_threshold : float
        If predicted probability for Draw (class=1) exceeds this value,
        predict Draw regardless of which class has the highest raw probability.
        Counteracts class-imbalance suppression of draw predictions.
        Default 0.28 — tune between 0.25 and 0.35 based on validation performance.
    """
    # ── Raw predictions ──────────────────────────────────────────────────────
    y_pred_raw = model.predict(X_test)

    # ── Probability-based draw override ──────────────────────────────────────
    probs = model.predict_proba(X_test)   # shape: (n, 3) — columns: [0=Away, 1=Draw, 2=Home]

    # Class order: model was trained on Target mapped as A=0, D=1, H=2
    draw_probs = probs[:, 1]

    y_pred_adjusted = y_pred_raw.copy()
    y_pred_adjusted[draw_probs >= draw_threshold] = 1   # override to Draw

    # ── Metrics ──────────────────────────────────────────────────────────────
    acc_raw = accuracy_score(y_test, y_pred_raw)
    acc_adj = accuracy_score(y_test, y_pred_adjusted)

    f1_raw  = f1_score(y_test, y_pred_raw,      average="macro", zero_division=0)
    f1_adj  = f1_score(y_test, y_pred_adjusted,  average="macro", zero_division=0)

    if verbose:
        print(f"\n{'='*55}")
        print(f"  Raw predictions   → Accuracy: {acc_raw:.4f}  |  F1-macro: {f1_raw:.4f}")
        print(f"  Draw-adj preds    → Accuracy: {acc_adj:.4f}  |  F1-macro: {f1_adj:.4f}")
        print(f"  (draw_threshold = {draw_threshold})")
        print(f"{'='*55}")

        print("\n--- Classification report (draw-adjusted) ---")
        print(classification_report(
            y_test, y_pred_adjusted,
            target_names=["Away win", "Draw", "Home win"],
            zero_division=0,
        ))

        print("--- Confusion matrix (draw-adjusted) ---")
        print("Rows = Actual  |  Cols = Predicted  |  [Away, Draw, Home]")
        cm = confusion_matrix(y_test, y_pred_adjusted)
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Away", "Actual Draw", "Actual Home"],
            columns=["Pred Away",  "Pred Draw",  "Pred Home"],
        )
        print(cm_df.to_string())

        # Per-class recall summary
        print("\n--- Per-class recall (draw-adjusted) ---")
        recalls = cm.diagonal() / cm.sum(axis=1)
        for name, r in zip(["Away win", "Draw", "Home win"], recalls):
            bar = "█" * int(r * 20)
            print(f"  {name:<12}  {r:.2f}  {bar}")

        # Draw probability distribution insight
        print(f"\n--- Draw probability stats (all test matches) ---")
        print(f"  Mean  draw prob : {draw_probs.mean():.3f}")
        print(f"  Median draw prob: {np.median(draw_probs):.3f}")
        print(f"  Matches pred as draw (adjusted): {(y_pred_adjusted == 1).sum()} "
              f"/ {len(y_pred_adjusted)}")
        print(f"  Actual draws in test set        : {(y_test == 1).sum()} "
              f"/ {len(y_test)}\n")

    return {
        "accuracy_raw":      acc_raw,
        "accuracy_adjusted": acc_adj,
        "f1_macro_raw":      f1_raw,
        "f1_macro_adjusted": f1_adj,
        "y_pred_raw":        y_pred_raw,
        "y_pred_adjusted":   y_pred_adjusted,
        "draw_probs":        draw_probs,
    }


def find_best_draw_threshold(model, X_val, y_val, thresholds=None):
    """
    Sweep draw_threshold values and return the one maximising f1_macro.
    Use on a held-out validation set (NOT the test set) to avoid overfitting.
    """
    if thresholds is None:
        thresholds = np.arange(0.20, 0.45, 0.02)

    probs      = model.predict_proba(X_val)
    draw_probs = probs[:, 1]
    y_pred_raw = model.predict(X_val)

    best_t, best_f1 = 0.28, 0.0
    print("\n[Threshold sweep — f1_macro]")
    for t in thresholds:
        y_adj = y_pred_raw.copy()
        y_adj[draw_probs >= t] = 1
        f1 = f1_score(y_val, y_adj, average="macro", zero_division=0)
        marker = " ← best" if f1 > best_f1 else ""
        print(f"  threshold={t:.2f}  f1_macro={f1:.4f}{marker}")
        if f1 > best_f1:
            best_f1 = f1
            best_t  = t

    print(f"\nBest threshold: {best_t:.2f}  →  f1_macro: {best_f1:.4f}")
    return best_t