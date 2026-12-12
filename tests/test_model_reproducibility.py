"""Verify saved model + threshold reproduce TP=57, FP=9, FN=18 on Test."""

import joblib
from sklearn.metrics import confusion_matrix

from src.baseline import load_and_split_by_time
from src.config import DATA_DIR, MODELS_DIR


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
