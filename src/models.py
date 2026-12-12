"""Compare classic ML fraud models using a chronological train/val/test split.

Split design (no shuffling, no data leakage):
- First 80% of data by Time -> train_full
  - First 80% of train_full -> train (used to fit models)
  - Last 20% of train_full  -> validation (used to compare models)
- Last 20% of data by Time  -> test (touched ONLY ONCE at the end for the winner)
"""

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.baseline import load_and_split_by_time
from src.config import DATA_DIR, RANDOM_STATE


def split_train_val_by_time(X_train_full, y_train_full, train_ratio: float = 0.8):
    """Split train_full chronologically into train and validation sets."""
    split_index = int(len(X_train_full) * train_ratio)

    X_tr = X_train_full.iloc[:split_index].copy()
    y_tr = y_train_full.iloc[:split_index].copy()

    X_val = X_train_full.iloc[split_index:].copy()
    y_val = y_train_full.iloc[split_index:].copy()

    return X_tr, X_val, y_tr, y_val


def build_preprocessor() -> ColumnTransformer:
    """Scale Amount and Time only; leave V1..V28 unchanged."""
    return ColumnTransformer(
        transformers=[
            ("scale_amt_time", RobustScaler(), ["Amount", "Time"]),
        ],
        remainder="passthrough",
    )


def compute_scale_pos_weight(y_train) -> float:
    """Compute negative-to-positive class ratio from training labels only."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    return neg_count / pos_count


def build_models(y_train) -> dict:
    """Create candidate models using parameters derived strictly from y_train."""
    scale_pos_weight = compute_scale_pos_weight(y_train)

    # 1. Baseline Logistic Regression with balanced class weights
    lr_balanced = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # 2. Logistic Regression with SMOTE inside imblearn Pipeline.
    # RobustScaler runs BEFORE SMOTE so neighbor distances are not skewed by Amount/Time.
    lr_smote = ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # 3. Random Forest with balanced_subsample weighting per bootstrap tree
    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # 4. XGBoost with scale_pos_weight computed on train only
    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return {
        "LogisticRegression (balanced)": lr_balanced,
        "LogisticRegression + SMOTE": lr_smote,
        "RandomForest (balanced_subsample)": rf_model,
        "XGBoost (scale_pos_weight)": xgb_model,
    }


def evaluate_metrics(model, X, y) -> dict:
    """Return Precision, Recall, F1, and PR-AUC at the default 0.5 threshold."""
    y_pred = model.predict(X)
    y_scores = model.predict_proba(X)[:, 1]

    return {
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1": f1_score(y, y_pred, zero_division=0),
        "PR-AUC": average_precision_score(y, y_scores),
    }


def main() -> None:
    """Train all candidate models, compare on validation, and test the winner once."""
    data_path = DATA_DIR / "creditcard.csv"
    X_train_full, X_test, y_train_full, y_test = load_and_split_by_time(data_path)
    X_tr, X_val, y_tr, y_val = split_train_val_by_time(X_train_full, y_train_full)

    print("=== CHRONOLOGICAL SPLITS ===")
    print(f"Train     : {len(X_tr):,} rows | Fraud: {int(y_tr.sum())}")
    print(f"Validation: {len(X_val):,} rows | Fraud: {int(y_val.sum())}")
    print(f"Test      : {len(X_test):,} rows | Fraud: {int(y_test.sum())}")
    print(f"XGBoost scale_pos_weight (from Train only): {compute_scale_pos_weight(y_tr):.2f}\n")

    # Fit each model on Train ONLY, then score on Validation
    models = build_models(y_tr)
    results = []

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_tr, y_tr)
        scores = evaluate_metrics(model, X_val, y_val)
        scores["Model"] = name
        results.append(scores)

    # Display comparison table sorted by validation PR-AUC
    results_df = pd.DataFrame(results)[["Model", "Precision", "Recall", "F1", "PR-AUC"]]
    results_df = results_df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)

    print("\n=== VALIDATION COMPARISON (DEFAULT 0.5 THRESHOLD) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Pick the best model by validation PR-AUC
    best_model_name = results_df.loc[0, "Model"]
    print(f"\nBest model by validation PR-AUC: {best_model_name}")

    # Refit ONLY the winning model on full 80% training data and touch Test ONCE
    final_models = build_models(y_train_full)
    best_model = final_models[best_model_name]
    best_model.fit(X_train_full, y_train_full)

    test_metrics = evaluate_metrics(best_model, X_test, y_test)
    test_pred = best_model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

    print(f"\n=== FINAL TEST EVALUATION (TOUCHED ONCE): {best_model_name} ===")
    print(f"Precision: {test_metrics['Precision']:.4f}")
    print(f"Recall   : {test_metrics['Recall']:.4f}")
    print(f"F1       : {test_metrics['F1']:.4f}")
    print(f"PR-AUC   : {test_metrics['PR-AUC']:.4f}")
    print("Confusion Matrix:")
    print(f"  TN (Legit -> Legit): {tn:,} | FP (Legit -> Fraud): {fp:,}")
    print(f"  FN (Fraud -> Legit): {fn:,} | TP (Fraud -> Fraud): {tp:,}")


if __name__ == "__main__":
    main()
