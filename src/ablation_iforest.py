"""Part A: Time feature ablation for XGBoost.
Part B: Unsupervised Isolation Forest check on missed frauds vs extra false alarms.

All model/setup selection and threshold tuning happen strictly on Train/Validation.
Test is evaluated ONCE after selecting the best Time ablation setup.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from xgboost import XGBClassifier

from src.baseline import load_and_split_by_time
from src.config import DATA_DIR, MODELS_DIR, RANDOM_STATE
from src.features import to_hour_of_day, to_without_time
from src.models import compute_scale_pos_weight, split_train_val_by_time
from src.threshold import find_optimal_thresholds


def prepare_time_features(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Transform raw features according to the chosen Time ablation mode."""
    out = df.copy()
    if mode == "with_time":
        return out
    if mode == "without_time":
        return out.drop(columns=["Time"])
    if mode == "with_hour_of_day":
        out["hour_of_day"] = (out["Time"] % 86400) / 3600.0
        return out.drop(columns=["Time"])
    raise ValueError(f"Unknown mode: {mode}")


def build_xgb_pipeline_for_mode(mode: str, scale_pos_weight: float) -> Pipeline:
    """Build an XGBoost Pipeline for a specific Time feature setup."""
    steps = []

    if mode == "with_time":
        scale_cols = ["Amount", "Time"]
    elif mode == "without_time":
        steps.append(("time_feature", FunctionTransformer(to_without_time, validate=False)))
        scale_cols = ["Amount"]
    elif mode == "with_hour_of_day":
        steps.append(("time_feature", FunctionTransformer(to_hour_of_day, validate=False)))
        scale_cols = ["Amount", "hour_of_day"]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    preprocessor = ColumnTransformer(
        transformers=[("scale_cols", RobustScaler(), scale_cols)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")

    classifier = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    steps.append(("preprocessor", preprocessor))
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)


def run_time_ablation(X_train_full, y_train_full, X_tr, y_tr, X_val, y_val) -> pd.DataFrame:
    """Evaluate all 3 Time setups on Validation and 4-fold TimeSeriesSplit CV."""
    modes = ["with_time", "without_time", "with_hour_of_day"]
    tscv = TimeSeriesSplit(n_splits=4)
    rows = []

    for mode in modes:
        print(f"Evaluating Time mode: {mode}...")

        # 1. Single chronological Validation PR-AUC
        spw_tr = compute_scale_pos_weight(y_tr)
        val_pipe = build_xgb_pipeline_for_mode(mode, spw_tr)
        val_pipe.fit(X_tr, y_tr)
        val_probs = val_pipe.predict_proba(X_val)[:, 1]
        val_pr_auc = average_precision_score(y_val, val_probs)

        # 2. 4-fold TimeSeriesSplit CV on train_full
        fold_scores = []
        for tr_idx, val_idx in tscv.split(X_train_full):
            X_f_tr = X_train_full.iloc[tr_idx]
            y_f_tr = y_train_full.iloc[tr_idx]
            X_f_val = X_train_full.iloc[val_idx]
            y_f_val = y_train_full.iloc[val_idx]

            spw_fold = compute_scale_pos_weight(y_f_tr)
            fold_pipe = build_xgb_pipeline_for_mode(mode, spw_fold)
            fold_pipe.fit(X_f_tr, y_f_tr)
            f_probs = fold_pipe.predict_proba(X_f_val)[:, 1]
            fold_scores.append(average_precision_score(y_f_val, f_probs))

        rows.append(
            {
                "Mode": mode,
                "Val PR-AUC": float(val_pr_auc),
                "CV Mean PR-AUC": float(np.mean(fold_scores)),
                "CV Std PR-AUC": float(np.std(fold_scores, ddof=1)),
            }
        )

    ablation_df = pd.DataFrame(rows).sort_values(
        ["CV Mean PR-AUC", "Val PR-AUC"], ascending=False
    )
    return ablation_df.reset_index(drop=True)


def run_part_a(X_train_full, y_train_full, X_tr, y_tr, X_val, y_val, X_test, y_test):
    """Run Part A (Time ablation), tune threshold on val, test once, and save."""
    print("==========================================")
    print("PART A: TIME FEATURE ABLATION (XGBOOST)")
    print("==========================================")

    ablation_df = run_time_ablation(X_train_full, y_train_full, X_tr, y_tr, X_val, y_val)
    print("\nTime Ablation Results (Train/Val Only):")
    print(ablation_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_mode = ablation_df.loc[0, "Mode"]
    print(f"\nBest setup by CV Mean PR-AUC: {best_mode}")

    # Re-tune threshold on Validation for the winning setup
    spw_tr = compute_scale_pos_weight(y_tr)
    val_pipe = build_xgb_pipeline_for_mode(best_mode, spw_tr)
    val_pipe.fit(X_tr, y_tr)
    val_probs = val_pipe.predict_proba(X_val)[:, 1]

    val_thresh_options = pd.DataFrame(
        find_optimal_thresholds(y_val, val_probs, min_precision=0.80)
    )
    print(f"\nValidation Threshold Options for {best_mode}:")
    print(val_thresh_options.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Select Max Recall subject to Precision >= 0.80 (fallback to Max F1 if needed)
    chosen_row = val_thresh_options[
        val_thresh_options["Objective"] == "Max Recall (P >= 0.80)"
    ].iloc[0]
    if pd.isna(chosen_row["Threshold"]):
        chosen_row = val_thresh_options[val_thresh_options["Objective"] == "Max F1"].iloc[0]

    chosen_threshold = float(chosen_row["Threshold"])
    print(f"\nChosen Threshold ({chosen_row['Objective']}): {chosen_threshold:.4f}")

    # Retrain winning setup on full 80% train_full and evaluate ONCE on Test
    spw_full = compute_scale_pos_weight(y_train_full)
    final_pipeline = build_xgb_pipeline_for_mode(best_mode, spw_full)
    final_pipeline.fit(X_train_full, y_train_full)

    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= chosen_threshold).astype(int)

    precision = precision_score(y_test, test_preds, zero_division=0)
    recall = recall_score(y_test, test_preds, zero_division=0)
    f1 = f1_score(y_test, test_preds, zero_division=0)
    pr_auc = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    print(f"\n=== PART A TEST EVALUATION (TOUCHED ONCE): {best_mode} ===")
    print(f"Threshold: {chosen_threshold:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}")
    print("Confusion Matrix:")
    print(f"  TN (Legit -> Legit): {tn:,} | FP (Legit -> Fraud): {fp:,}")
    print(f"  FN (Fraud -> Legit): {fn:,} | TP (Fraud -> Fraud): {tp:,}")

    # Update saved model and threshold metadata together
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline_path = MODELS_DIR / "xgb_fraud_pipeline.joblib"
    metadata_path = MODELS_DIR / "model_metadata.joblib"

    joblib.dump(final_pipeline, pipeline_path)
    joblib.dump(
        {
            "model_name": f"XGBoost ({best_mode})",
            "time_mode": best_mode,
            "threshold": chosen_threshold,
            "raw_input_columns": list(X_train_full.columns),
            "scale_pos_weight": float(spw_full),
        },
        metadata_path,
    )
    print(f"\nUpdated saved pipeline: {pipeline_path}")
    print(f"Updated saved metadata: {metadata_path}")

    return test_preds


def run_part_b(X_tr, y_val, X_val, y_test, X_test, xgb_test_preds) -> None:
    """Fit unsupervised IsolationForest on Train features only and inspect missed frauds."""
    print("\n==========================================")
    print("PART B: ISOLATION FOREST (UNSUPERVISED)")
    print("==========================================")

    # Use V1..V28 and Amount ONLY (no Time, no labels)
    iforest_cols = [col for col in X_tr.columns if col != "Time"]
    X_tr_iso = X_tr[iforest_cols]
    X_val_iso = X_val[iforest_cols]
    X_test_iso = X_test[iforest_cols]

    # Fit Isolation Forest on Train features only (unsupervised: no y_tr)
    iforest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    print(f"Fitting IsolationForest on {len(X_tr_iso):,} Train rows (no labels, no Time)...")
    iforest.fit(X_tr_iso)

    # Negate decision_function so higher score = more anomalous
    tr_scores = -iforest.decision_function(X_tr_iso)
    val_scores = -iforest.decision_function(X_val_iso)
    test_scores = -iforest.decision_function(X_test_iso)

    val_pr_auc = average_precision_score(y_val, val_scores)
    test_pr_auc = average_precision_score(y_test, test_scores)

    print(f"Isolation Forest Validation PR-AUC: {val_pr_auc:.4f}")
    print(f"Isolation Forest Test PR-AUC      : {test_pr_auc:.4f}")

    # Inspect frauds that XGBoost MISSED (False Negatives on Test)
    fn_mask = (y_test.values == 1) & (xgb_test_preds == 0)
    legit_not_flagged_mask = (y_test.values == 0) & (xgb_test_preds == 0)
    total_fn = int(fn_mask.sum())

    print(f"\nXGBoost missed {total_fn} frauds (False Negatives) on Test.")

    # Check high-anomaly cutoffs calibrated from Train percentiles (no test leakage)
    cutoff_specs = [
        ("IForest default (score > 0)", 0.0),
        ("Train 99.0th pct (top 1.0%)", float(np.percentile(tr_scores, 99.0))),
        ("Train 99.5th pct (top 0.5%)", float(np.percentile(tr_scores, 99.5))),
        ("Train 99.8th pct (top 0.2%)", float(np.percentile(tr_scores, 99.8))),
    ]

    comparison_rows = []
    for label, cutoff in cutoff_specs:
        iso_flagged = test_scores >= cutoff
        caught_fn = int((fn_mask & iso_flagged).sum())
        extra_fp = int((legit_not_flagged_mask & iso_flagged).sum())

        # Combined OR rule: flag if XGBoost OR IsolationForest flags it
        combined_preds = ((xgb_test_preds == 1) | iso_flagged).astype(int)
        comb_prec = precision_score(y_test, combined_preds, zero_division=0)
        comb_rec = recall_score(y_test, combined_preds, zero_division=0)
        comb_f1 = f1_score(y_test, combined_preds, zero_division=0)

        comparison_rows.append(
            {
                "Anomaly Cutoff": label,
                "Score >= ": cutoff,
                "Missed Frauds Caught": f"{caught_fn}/{total_fn}",
                "Extra False Alarms": extra_fp,
                "Combined Precision": comb_prec,
                "Combined Recall": comb_rec,
                "Combined F1": comb_f1,
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    print("\nAdding Isolation Forest on top of XGBoost (Test Impact):")
    print(comp_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main() -> None:
    """Run Part A (Time ablation) followed by Part B (Isolation Forest)."""
    data_path = DATA_DIR / "creditcard.csv"
    X_train_full, X_test, y_train_full, y_test = load_and_split_by_time(data_path)
    X_tr, X_val, y_tr, y_val = split_train_val_by_time(X_train_full, y_train_full)

    xgb_test_preds = run_part_a(
        X_train_full, y_train_full, X_tr, y_tr, X_val, y_val, X_test, y_test
    )
    run_part_b(X_tr, y_val, X_val, y_test, X_test, xgb_test_preds)


if __name__ == "__main__":
    main()
