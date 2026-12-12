"""Time-based train/test split and baseline fraud models.

Steps:
1. Sort transactions chronologically by Time (first 80% train, last 20% test).
2. Run a DummyClassifier that always predicts Legit (0) to show the accuracy trap.
3. Run LogisticRegression(class_weight='balanced') inside a Pipeline with
   RobustScaler applied ONLY to Amount and Time (fitted on train only).
4. Report Precision, Recall, F1, PR-AUC, and Confusion Matrix on the test set.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import DATA_DIR, RANDOM_STATE


def load_and_split_by_time(csv_path, train_ratio: float = 0.8):
    """Load data, sort by Time, and split chronologically without shuffling."""
    df = pd.read_csv(csv_path)

    # Sort from earliest to latest transaction so past predicts future
    df = df.sort_values("Time").reset_index(drop=True)

    split_index = int(len(df) * train_ratio)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    # Separate features (X) and target label (y)
    X_train = train_df.drop(columns=["Class"])
    y_train = train_df["Class"]

    X_test = test_df.drop(columns=["Class"])
    y_test = test_df["Class"]

    return X_train, X_test, y_train, y_test


def evaluate_model(name: str, y_true, y_pred, y_scores) -> None:
    """Print fraud evaluation metrics and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    print(f"=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")
    print("Confusion Matrix (rows=Actual, cols=Predicted):")
    print(f"  TN (Legit -> Legit): {tn:,} | FP (Legit -> Fraud): {fp:,}")
    print(f"  FN (Fraud -> Legit): {fn:,} | TP (Fraud -> Fraud): {tp:,}")
    print()


def main() -> None:
    """Run chronological split, dummy baseline, and Logistic Regression baseline."""
    data_path = DATA_DIR / "creditcard.csv"
    X_train, X_test, y_train, y_test = load_and_split_by_time(data_path)

    # 1. Print split summary and fraud counts
    train_fraud = int(y_train.sum())
    test_fraud = int(y_test.sum())
    print("=== 1. CHRONOLOGICAL SPLIT (80% TRAIN / 20% TEST) ===")
    print(
        f"Train: {len(X_train):,} rows | Fraud: {train_fraud} "
        f"({100 * train_fraud / len(X_train):.4f}%)"
    )
    print(
        f"Test : {len(X_test):,} rows | Fraud: {test_fraud} "
        f"({100 * test_fraud / len(X_test):.4f}%)"
    )
    print(
        f"Train Time range: {X_train['Time'].min():.0f}s to {X_train['Time'].max():.0f}s"
    )
    print(
        f"Test  Time range: {X_test['Time'].min():.0f}s to {X_test['Time'].max():.0f}s\n"
    )

    # 2. Dummy baseline: always predict 0 (Legit)
    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_scores = dummy.predict_proba(X_test)[:, 1]
    evaluate_model("2. Dummy Baseline (Always Predict Legit)", y_test, dummy_pred, dummy_scores)

    # 3. Preprocessing: scale ONLY Amount and Time; pass V1..V28 through unchanged
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale_amt_time", RobustScaler(), ["Amount", "Time"]),
        ],
        remainder="passthrough",
    )

    # 4. Logistic Regression inside a Pipeline so scaler fits on train ONLY
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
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

    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)
    lr_scores = lr_pipeline.predict_proba(X_test)[:, 1]

    evaluate_model(
        "3. Logistic Regression (class_weight='balanced' + RobustScaler)",
        y_test,
        lr_pred,
        lr_scores,
    )


if __name__ == "__main__":
    main()
