"""Generate SHAP explanations for the saved final XGBoost pipeline.

Steps:
1. Load the saved pipeline and threshold from models/ (never retrain or overwrite).
2. Compute SHAP values with TreeExplainer on a 2,000-row sample of the test set
   and save a top-15 summary plot to reports/.
3. Generate SHAP waterfall plots for 3 true positives and 1 false positive.
"""

import joblib
import matplotlib

# Save plots directly to files without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR, RANDOM_STATE


def save_waterfall_plot(explanation, title: str, output_path) -> None:
    """Create and save a SHAP waterfall plot for a single transaction."""
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(title, pad=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    """Load saved final pipeline and generate global + local SHAP plots."""
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = MODELS_DIR / "xgb_fraud_pipeline.joblib"
    metadata_path = MODELS_DIR / "model_metadata.joblib"
    if not pipeline_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Saved model not found in models/. Run `python -m src.ablation_iforest` first."
        )

    # 1. Load saved pipeline and threshold without modifying them
    pipeline = joblib.load(pipeline_path)
    metadata = joblib.load(metadata_path)
    threshold = float(metadata["threshold"])
    model_name = str(metadata["model_name"])
    print(f"Loaded saved model: {model_name} | Fixed threshold: {threshold:.4f}")

    # 2. Load chronological 20% test split
    data_path = DATA_DIR / "creditcard.csv"
    _, X_test, _, y_test = load_and_split_by_time(data_path)

    # 3. Extract feature pipeline (all steps before classifier) and TreeExplainer
    feature_pipeline = pipeline[:-1]
    xgb_model = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(xgb_model)

    # Sample 2,000 test transactions for global SHAP summary
    X_test_sample = X_test.sample(n=2000, random_state=RANDOM_STATE)
    X_test_sample_t = feature_pipeline.transform(X_test_sample)
    sample_shap = explainer(X_test_sample_t)

    summary_path = reports_dir / "shap_summary_top15.png"
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        sample_shap.values,
        X_test_sample_t,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Summary Plot (Top 15 Features on 2,000 Test Samples)")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"Saved SHAP summary plot to: {summary_path}\n")

    # 4. Find 3 True Positives and 1 False Positive on Test at fixed threshold
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    tp_positions = np.where((y_test.values == 1) & (test_preds == 1))[0]
    fp_positions = np.where((y_test.values == 0) & (test_preds == 1))[0]

    selected_cases = [
        ("TP_1", int(tp_positions[0]), "True Positive #1 (Caught Fraud)", "shap_waterfall_tp_1.png"),
        ("TP_2", int(tp_positions[1]), "True Positive #2 (Caught Fraud)", "shap_waterfall_tp_2.png"),
        ("TP_3", int(tp_positions[2]), "True Positive #3 (Caught Fraud)", "shap_waterfall_tp_3.png"),
        ("FP_1", int(fp_positions[0]), "False Positive #1 (False Alarm)", "shap_waterfall_fp_1.png"),
    ]

    print("=== SELECTED TEST TRANSACTIONS FOR WATERFALL PLOTS ===")
    for tag, pos, label, filename in selected_cases:
        row_raw = X_test.iloc[[pos]]
        row_transformed = feature_pipeline.transform(row_raw)
        row_shap = explainer(row_transformed)[0]

        actual_class = int(y_test.iloc[pos])
        prob = float(test_probs[pos])
        raw_amount = float(row_raw["Amount"].iloc[0])
        raw_time = float(row_raw["Time"].iloc[0])

        # Find top 3 features by absolute SHAP contribution for console summary
        abs_vals = np.abs(row_shap.values)
        top_idx = np.argsort(abs_vals)[::-1][:3]
        top_features = [
            f"{row_transformed.columns[i]} ({row_shap.values[i]:+.2f})"
            for i in top_idx
        ]

        print(
            f"{tag} | test_pos={pos} | Actual={actual_class} | Prob={prob:.4f} "
            f"| Amount=${raw_amount:.2f} | Time={raw_time:.0f}s "
            f"| Top SHAP: {', '.join(top_features)}"
        )

        title = f"{label} | Prob={prob:.3f} | Amount=${raw_amount:.2f}"
        save_waterfall_plot(row_shap, title, reports_dir / filename)


if __name__ == "__main__":
    main()
