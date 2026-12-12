"""Threshold tuning on validation and TimeSeriesSplit CV across models.

Steps:
1. Train LR+SMOTE, RandomForest, and XGBoost on Train (first 80% of train_full).
2. Plot Precision-Recall curves on Validation (last 20% of train_full).
3. Find two thresholds per model on Validation:
   - Maximize Recall subject to Precision >= 0.80
   - Maximize F1 score
4. Run 4-fold TimeSeriesSplit CV on train_full to check mean and std of PR-AUC.
5. Select the final model and threshold using Validation/CV ONLY, refit on
   train_full, and evaluate ONCE on Test.
"""

import matplotlib

# Save figures without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, RANDOM_STATE
from src.models import (
    build_preprocessor,
    compute_scale_pos_weight,
    split_train_val_by_time,
)


def make_candidate_models(y_train) -> dict:
    """Build the 3 candidate models using training labels only."""
    scale_pos_weight = compute_scale_pos_weight(y_train)

    lr_smote = ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )

    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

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
        "LR + SMOTE": lr_smote,
        "RandomForest": rf_model,
        "XGBoost": xgb_model,
    }


def find_optimal_thresholds(y_true, y_scores, min_precision: float = 0.80) -> list:
    """Find validation thresholds for (1) Max Recall with P >= 0.80 and (2) Max F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

    # Align precision and recall with thresholds (drop final sentinel point)
    p = precision[:-1]
    r = recall[:-1]

    # Avoid division by zero when computing F1 at every threshold
    denom = p + r
    f1_scores = np.where(denom > 0, 2 * p * r / denom, 0.0)

    # Objective 1: Maximize Recall subject to Precision >= min_precision
    valid_mask = p >= min_precision
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        # Among valid thresholds, pick highest recall (break ties by precision)
        best_idx = max(valid_indices, key=lambda idx: (r[idx], p[idx]))
        obj1 = {
            "Objective": f"Max Recall (P >= {min_precision:.2f})",
            "Threshold": float(thresholds[best_idx]),
            "Precision": float(p[best_idx]),
            "Recall": float(r[best_idx]),
            "F1": float(f1_scores[best_idx]),
        }
    else:
        obj1 = {
            "Objective": f"Max Recall (P >= {min_precision:.2f})",
            "Threshold": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": np.nan,
        }

    # Objective 2: Maximize F1 score
    best_f1_idx = int(np.argmax(f1_scores))
    obj2 = {
        "Objective": "Max F1",
        "Threshold": float(thresholds[best_f1_idx]),
        "Precision": float(p[best_f1_idx]),
        "Recall": float(r[best_f1_idx]),
        "F1": float(f1_scores[best_f1_idx]),
    }

    return [obj1, obj2]


def plot_pr_curves(pr_data: dict, output_path) -> None:
    """Plot and save Validation Precision-Recall curves for all 3 models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, info in pr_data.items():
        precision = info["precision"]
        recall = info["recall"]
        pr_auc = info["pr_auc"]
        ax.plot(recall, precision, linewidth=2, label=f"{name} (PR-AUC = {pr_auc:.4f})")

    # Reference line showing precision >= 0.80 business target
    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1, label="Precision = 0.80 target")
    ax.set_title("Validation Precision-Recall Curves")
    ax.set_xlabel("Recall (Fraction of Fraud Caught)")
    ax.set_ylabel("Precision (Fraction of Alerts That Are Real Fraud)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def run_time_series_cv(X_train_full, y_train_full, n_splits: int = 4) -> pd.DataFrame:
    """Run chronological TimeSeriesSplit CV on train_full and summarize PR-AUC."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores = {"LR + SMOTE": [], "RandomForest": [], "XGBoost": []}

    for fold_num, (tr_idx, val_idx) in enumerate(tscv.split(X_train_full), start=1):
        X_f_tr = X_train_full.iloc[tr_idx]
        y_f_tr = y_train_full.iloc[tr_idx]
        X_f_val = X_train_full.iloc[val_idx]
        y_f_val = y_train_full.iloc[val_idx]

        print(
            f"CV Fold {fold_num}: train={len(X_f_tr):,} (fraud={int(y_f_tr.sum())}), "
            f"val={len(X_f_val):,} (fraud={int(y_f_val.sum())})"
        )

        # Build fresh models inside the fold so scale_pos_weight/SMOTE see train fold only
        fold_models = make_candidate_models(y_f_tr)
        for name, model in fold_models.items():
            model.fit(X_f_tr, y_f_tr)
            probs = model.predict_proba(X_f_val)[:, 1]
            score = average_precision_score(y_f_val, probs)
            fold_scores[name].append(score)

    summary_rows = []
    for name, scores in fold_scores.items():
        summary_rows.append(
            {
                "Model": name,
                "Fold 1": scores[0],
                "Fold 2": scores[1],
                "Fold 3": scores[2],
                "Fold 4": scores[3],
                "Mean PR-AUC": float(np.mean(scores)),
                "Std PR-AUC": float(np.std(scores, ddof=1)),
            }
        )

    cv_df = pd.DataFrame(summary_rows).sort_values("Mean PR-AUC", ascending=False)
    return cv_df.reset_index(drop=True)


def main() -> None:
    """Tune thresholds on validation, verify stability with CV, and test once."""
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Chronological split: 80% train_full, 20% untouched test
    data_path = DATA_DIR / "creditcard.csv"
    X_train_full, X_test, y_train_full, y_test = load_and_split_by_time(data_path)
    X_tr, X_val, y_tr, y_val = split_train_val_by_time(X_train_full, y_train_full)

    # 1. Fit models on Train and compute Validation PR curves & threshold options
    models = make_candidate_models(y_tr)
    pr_data = {}
    threshold_rows = []

    print("=== 1. TRAINING ON TRAIN SPLIT FOR VALIDATION TUNING ===")
    for name, model in models.items():
        print(f"Fitting {name}...")
        model.fit(X_tr, y_tr)
        val_probs = model.predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(y_val, val_probs)
        val_pr_auc = average_precision_score(y_val, val_probs)

        pr_data[name] = {
            "precision": precision,
            "recall": recall,
            "pr_auc": val_pr_auc,
        }

        for row in find_optimal_thresholds(y_val, val_probs, min_precision=0.80):
            row["Model"] = name
            row["Val PR-AUC"] = val_pr_auc
            threshold_rows.append(row)

    plot_path = reports_dir / "val_pr_curves.png"
    plot_pr_curves(pr_data, plot_path)
    print(f"Saved Validation PR curves to: {plot_path}\n")

    threshold_df = pd.DataFrame(threshold_rows)[
        ["Model", "Val PR-AUC", "Objective", "Threshold", "Precision", "Recall", "F1"]
    ]
    print("=== 2. VALIDATION THRESHOLD TUNING TABLE ===")
    print(threshold_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 3. TimeSeriesSplit CV on train_full (4 folds)
    print("\n=== 3. TIME-SERIES CROSS-VALIDATION (4 FOLDS ON TRAIN+VAL) ===")
    cv_df = run_time_series_cv(X_train_full, y_train_full, n_splits=4)
    print("\nCV PR-AUC Summary:")
    print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 4. Select final model using CV Mean PR-AUC, and select its Max Recall (P >= 0.80) threshold
    best_model_name = cv_df.loc[0, "Model"]
    best_row = threshold_df[
        (threshold_df["Model"] == best_model_name)
        & (threshold_df["Objective"] == "Max Recall (P >= 0.80)")
    ].iloc[0]

    # Fallback to Max F1 if Precision >= 0.80 was unattainable on validation
    if pd.isna(best_row["Threshold"]):
        best_row = threshold_df[
            (threshold_df["Model"] == best_model_name)
            & (threshold_df["Objective"] == "Max F1")
        ].iloc[0]

    chosen_threshold = float(best_row["Threshold"])
    chosen_objective = best_row["Objective"]

    print(
        f"\nSelected Model (from CV Mean PR-AUC): {best_model_name} "
        f"| Threshold ({chosen_objective} on Val): {chosen_threshold:.4f}"
    )

    # 5. Refit winning model on full 80% train_full and evaluate ONCE on untouched Test
    final_models = make_candidate_models(y_train_full)
    final_model = final_models[best_model_name]
    final_model.fit(X_train_full, y_train_full)

    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= chosen_threshold).astype(int)

    test_precision = precision_score(y_test, test_preds, zero_division=0)
    test_recall = recall_score(y_test, test_preds, zero_division=0)
    test_f1 = f1_score(y_test, test_preds, zero_division=0)
    test_pr_auc = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    print(f"\n=== 4. FINAL TEST EVALUATION (TOUCHED ONCE): {best_model_name} ===")
    print(f"Applied Threshold: {chosen_threshold:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall   : {test_recall:.4f}")
    print(f"F1 Score : {test_f1:.4f}")
    print(f"PR-AUC   : {test_pr_auc:.4f}")
    print("Confusion Matrix:")
    print(f"  TN (Legit -> Legit): {tn:,} | FP (Legit -> Fraud): {fp:,}")
    print(f"  FN (Fraud -> Legit): {fn:,} | TP (Fraud -> Fraud): {tp:,}")


if __name__ == "__main__":
    main()
