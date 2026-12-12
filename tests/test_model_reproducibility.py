"""Verify saved model and committed test_scores.csv reproduce TP=57, FP=9, FN=18."""

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR


def test_saved_model_reproduces_locked_confusion_matrix():
    """Saved XGBoost pipeline + threshold must reproduce exact Test confusion matrix."""
    _, X_test, _, y_test = load_and_split_by_time(DATA_DIR / "creditcard.csv")
    pipeline = joblib.load(MODELS_DIR / "xgb_fraud_pipeline.joblib")
    metadata = joblib.load(MODELS_DIR / "model_metadata.joblib")

    threshold = float(metadata["threshold"])
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    assert tp == 57
    assert fp == 9
    assert fn == 18
    assert tn == 56878


def test_test_scores_csv_reproduces_locked_confusion_matrix():
    """Committed reports/test_scores.csv must reproduce TP=57, FP=9, FN=18 at 0.2682."""
    scores_df = pd.read_csv(BASE_DIR / "reports" / "test_scores.csv")

    assert len(scores_df) == 56962
    assert int(scores_df["true_label"].sum()) == 75

    preds = (scores_df["fraud_probability"].values >= 0.2682).astype(int)
    tn, fp, fn, tp = confusion_matrix(scores_df["true_label"].values, preds).ravel()

    assert tp == 57
    assert fp == 9
    assert fn == 18
    assert tn == 56878
