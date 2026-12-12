"""Generate reports/results.md directly from saved artifacts, dataset, and logs.

Why this script exists:
- Prevents copying metrics from memory into documentation.
- Re-computes dataset/split stats, baseline/CV/ablation/IsolationForest metrics,
  and reads the saved XGBoost model + drift_decisions.log from disk.
"""

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.ablation_iforest import build_xgb_pipeline_for_mode
from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR, RANDOM_STATE
from src.models import (
    build_models,
    build_preprocessor,
    compute_scale_pos_weight,
    evaluate_metrics,
    split_train_val_by_time,
)

REPORTS_DIR = BASE_DIR / "reports"


def main() -> None:
    """Compute all verified metrics from artifacts/data/logs and write results.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data_path = DATA_DIR / "creditcard.csv"

    # 1. Dataset overview
    df = pd.read_csv(data_path).sort_values("Time").reset_index(drop=True)
    n_rows, n_cols = df.shape
    data_size_mb = data_path.stat().st_size / 1_000_000.0
    legit_total = int((df["Class"] == 0).sum())
    fraud_total = int((df["Class"] == 1).sum())
    fraud_pct = 100.0 * fraud_total / n_rows
    missing_total = int(df.isnull().sum().sum())

    # 2. Chronological splits
    X_train_full, X_test, y_train_full, y_test = load_and_split_by_time(data_path)
    X_tr, X_val, y_tr, y_val = split_train_val_by_time(X_train_full, y_train_full)

    # 3. Saved final model + threshold evaluation on Test
    saved_pipeline = joblib.load(MODELS_DIR / "xgb_fraud_pipeline.joblib")
    metadata = joblib.load(MODELS_DIR / "model_metadata.joblib")
    saved_threshold = float(metadata["threshold"])
    model_name = str(metadata["model_name"])
    pipe_size_kb = (MODELS_DIR / "xgb_fraud_pipeline.joblib").stat().st_size / 1024.0

    test_probs = saved_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= saved_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
    final_test = {
        "Precision": precision_score(y_test, test_preds, zero_division=0),
        "Recall": recall_score(y_test, test_preds, zero_division=0),
        "F1": f1_score(y_test, test_preds, zero_division=0),
        "PR-AUC": average_precision_score(y_test, test_probs),
    }

    # 4. Dummy + Logistic Regression baseline on Test
    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(X_train_full, y_train_full)
    dummy_pred = dummy.predict(X_test)
    dummy_prob = dummy.predict_proba(X_test)[:, 1]
    dummy_acc = float((dummy_pred == y_test).mean())
    dummy_pr_auc = float(average_precision_score(y_test, dummy_prob))

    lr_base = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    lr_base.fit(X_train_full, y_train_full)
    lr_base_test = evaluate_metrics(lr_base, X_test, y_test)
    lr_base_acc = float((lr_base.predict(X_test) == y_test).mean())

    # 5. Validation model comparison (default 0.5 threshold)
    cand_models = build_models(y_tr)
    val_rows = []
    for name, mdl in cand_models.items():
        mdl.fit(X_tr, y_tr)
        metrics = evaluate_metrics(mdl, X_val, y_val)
        metrics["Model"] = name
        val_rows.append(metrics)
    val_df = pd.DataFrame(val_rows)[["Model", "Precision", "Recall", "F1", "PR-AUC"]]
    val_df = val_df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)

    # 6. 4-fold TimeSeriesSplit CV across Time ablation modes (XGBoost)
    tscv = TimeSeriesSplit(n_splits=4)
    cv_val_frauds = [int(y_train_full.iloc[val_idx].sum()) for _, val_idx in tscv.split(X_train_full)]
    ablation_rows = []
    for mode in ["with_hour_of_day", "with_time", "without_time"]:
        spw_tr = compute_scale_pos_weight(y_tr)
        val_pipe = build_xgb_pipeline_for_mode(mode, spw_tr)
        val_pipe.fit(X_tr, y_tr)
        v_pr = average_precision_score(y_val, val_pipe.predict_proba(X_val)[:, 1])

        fold_prs = []
        for tr_idx, val_idx in tscv.split(X_train_full):
            X_f_tr, y_f_tr = X_train_full.iloc[tr_idx], y_train_full.iloc[tr_idx]
            X_f_val, y_f_val = X_train_full.iloc[val_idx], y_train_full.iloc[val_idx]
            f_pipe = build_xgb_pipeline_for_mode(mode, compute_scale_pos_weight(y_f_tr))
            f_pipe.fit(X_f_tr, y_f_tr)
            fold_prs.append(
                average_precision_score(y_f_val, f_pipe.predict_proba(X_f_val)[:, 1])
            )
        ablation_rows.append(
            {
                "Mode": mode,
                "Val PR-AUC": float(v_pr),
                "CV Mean PR-AUC": float(np.mean(fold_prs)),
                "CV Std PR-AUC": float(np.std(fold_prs, ddof=1)),
            }
        )
    ablation_df = pd.DataFrame(ablation_rows).sort_values(
        "CV Mean PR-AUC", ascending=False
    )

    # 7. Unsupervised IsolationForest PR-AUC
    iso_cols = [c for c in X_tr.columns if c != "Time"]
    iso = IsolationForest(
        n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1
    )
    iso.fit(X_tr[iso_cols])
    iso_val_pr = float(average_precision_score(y_val, -iso.decision_function(X_val[iso_cols])))
    iso_test_pr = float(average_precision_score(y_test, -iso.decision_function(X_test[iso_cols])))

    # 8. Natural drift summary (Windows 7 and 8 out-of-sample + max KS)
    win_indices = np.array_split(np.arange(n_rows), 8)
    win_summary = []
    for w_i, idx in enumerate(win_indices, start=1):
        w_df = df.iloc[idx]
        w_probs = saved_pipeline.predict_proba(w_df.drop(columns=["Class"]))[:, 1]
        w_pr = float(average_precision_score(w_df["Class"], w_probs))
        v4_ks = float(ks_2samp(X_train_full["V4"], w_df["V4"]).statistic)
        win_summary.append(
            {
                "Window": w_i,
                "Frauds": int(w_df["Class"].sum()),
                "PR-AUC": w_pr,
                "V4 KS": v4_ks,
            }
        )
    win_df = pd.DataFrame(win_summary)

    # 9. Read saved drift_decisions.log
    drift_log_path = REPORTS_DIR / "drift_decisions.log"
    drift_log_text = drift_log_path.read_text(encoding="utf-8").strip()

    # Build clean markdown report
    lines = [
        "# FraudX Verified Results",
        "",
        "Generated automatically by `src/make_results.py` from saved artifacts, `data/creditcard.csv`, and `reports/drift_decisions.log`.",
        "",
        "## 1. Dataset & Chronological Splits",
        f"- **Dataset (`data/creditcard.csv`, {data_size_mb:.1f} MB):** {n_rows:,} rows x {n_cols} columns",
        f"- **Legit (`Class = 0`):** {legit_total:,} | **Fraud (`Class = 1`):** {fraud_total:,} (**{fraud_pct:.4f}%**)",
        f"- **Missing values:** {missing_total}",
        f"- **Train (first 64%):** {len(X_tr):,} rows | {int(y_tr.sum())} frauds",
        f"- **Validation (next 16%):** {len(X_val):,} rows | {int(y_val.sum())} frauds",
        f"- **Test (last 20%, chronological):** {len(X_test):,} rows | **{int(y_test.sum())} frauds** ({100.0 * int(y_test.sum()) / len(X_test):.4f}%)",
        "",
        "## 2. Test Baselines vs Final Saved Model",
        f"- **Saved Artifact:** `{model_name}` (`{pipe_size_kb:.1f} KB`), Validation-tuned threshold = `{saved_threshold:.4f}` (`Max Recall` subject to `Precision >= 0.80`)",
        "",
        "| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Dummy (Always Legit) | - | {dummy_acc:.4f} | 0.0000 | 0.0000 | 0.0000 | {dummy_pr_auc:.4f} |",
        f"| Logistic Regression (balanced) | 0.5000 | {lr_base_acc:.4f} | {lr_base_test['Precision']:.4f} | {lr_base_test['Recall']:.4f} | {lr_base_test['F1']:.4f} | {lr_base_test['PR-AUC']:.4f} |",
        f"| **{model_name} (Final)** | **{saved_threshold:.4f}** | **{(tn + tp) / len(y_test):.4f}** | **{final_test['Precision']:.4f}** | **{final_test['Recall']:.4f}** | **{final_test['F1']:.4f}** | **{final_test['PR-AUC']:.4f}** |",
        "",
        f"- **Final Test Confusion Matrix:** `TN = {tn:,}`, `FP = {fp}`, `FN = {fn}`, `TP = {tp}`",
        f"- **75-Fraud Caveat:** The 20% chronological test set contains only **{int(y_test.sum())} frauds**, so each single fraud changes Recall by `{100.0 / int(y_test.sum()):.2f}%`.",
        "- **Threshold Retraining Caveat:** Threshold was tuned on validation for a model trained on train only, then applied to the model retrained on train+validation.",
        "",
        "## 3. Validation Model Comparison (Default 0.5000 Threshold)",
        "| Model | Precision | Recall | F1 | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for _, row in val_df.iterrows():
        lines.append(
            f"| {row['Model']} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1']:.4f} | {row['PR-AUC']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Time Feature Ablation & 4-Fold `TimeSeriesSplit` CV (XGBoost)",
            f"- **4-Fold CV validation fraud counts:** {min(cv_val_frauds)} to {max(cv_val_frauds)} frauds per fold",
            "| Time Mode | Val PR-AUC | CV Mean PR-AUC | CV Std PR-AUC |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for _, row in ablation_df.iterrows():
        lines.append(
            f"| `{row['Mode']}` | {row['Val PR-AUC']:.4f} | {row['CV Mean PR-AUC']:.4f} | {row['CV Std PR-AUC']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Unsupervised Isolation Forest (No Labels, No Time)",
            f"- **Validation PR-AUC:** `{iso_val_pr:.4f}` | **Test PR-AUC:** `{iso_test_pr:.4f}`",
            "",
            "## 6. Natural Drift Check (Windows 7 & 8)",
            f"- **Window 7 (partly in-sample, ~40% in train):** `{int(win_df.loc[6, 'Frauds'])}` frauds, PR-AUC = `{win_df.loc[6, 'PR-AUC']:.4f}`, `V4` KS = `{win_df.loc[6, 'V4 KS']:.4f}`",
            f"- **Window 8 (fully out-of-sample):** `{int(win_df.loc[7, 'Frauds'])}` frauds, PR-AUC = `{win_df.loc[7, 'PR-AUC']:.4f}`, `V4` KS = `{win_df.loc[7, 'V4 KS']:.4f}`",
            "",
            "## 7. `[SIMULATED]` Drift & Controlled Retraining (`reports/drift_decisions.log`)",
            "```text",
            drift_log_text,
            "```",
            "",
        ]
    )

    out_path = REPORTS_DIR / "results.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote verified results to: {out_path}")


if __name__ == "__main__":
    main()
