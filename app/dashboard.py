"""Streamlit dashboard for the FraudX Adaptive Fraud Detection Engine.

Pages:
1. Try a transaction : Score a real test row or uploaded CSV with SHAP bar chart.
2. Model report      : Saved model PR curve, confusion matrix, threshold & 75-fraud caveat.
3. Drift demo        : Natural KS drift + clearly labelled [SIMULATED] adaptive retraining.
"""

from pathlib import Path
import sys

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
import streamlit as st

from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR

REPORTS_DIR = BASE_DIR / "reports"


@st.cache_resource
def load_model_bundle():
    """Load saved pipeline, threshold metadata, and SHAP explainer once."""
    pipeline = joblib.load(MODELS_DIR / "xgb_fraud_pipeline.joblib")
    metadata = joblib.load(MODELS_DIR / "model_metadata.joblib")
    explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
    return pipeline, metadata, explainer


@st.cache_data
def load_test_data():
    """Load the chronological 20% test split (cached)."""
    _, X_test, _, y_test = load_and_split_by_time(DATA_DIR / "creditcard.csv")
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


def plot_single_shap_bar(shap_vals: np.ndarray, feature_names: list, top_k: int = 10):
    """Build a horizontal bar chart of the top-k SHAP contributions."""
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    # Reverse order so the most important feature sits at the top
    top_idx = top_idx[::-1]

    names = [feature_names[i] for i in top_idx]
    vals = [float(shap_vals[i]) for i in top_idx]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, vals, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (Red = pushes toward Fraud, Blue = pushes toward Legit)")
    ax.set_title(f"Top {top_k} Feature Contributions (Log-Odds)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def render_try_transaction_page(pipeline, metadata, explainer) -> None:
    """Page 1: Score a real test row or uploaded CSV and explain with SHAP."""
    st.header("Try a Transaction")
    threshold = float(metadata["threshold"])
    feature_cols = list(metadata["raw_input_columns"])
    feature_pipeline = pipeline[:-1]

    mode = st.radio(
        "Choose input source:",
        ["Pick a real test transaction", "Upload a CSV file"],
        horizontal=True,
    )

    selected_row_df = None
    actual_label = None

    if mode == "Pick a real test transaction":
        X_test, y_test = load_test_data()
        filter_choice = st.selectbox(
            "Filter test transactions:",
            ["Known Fraud rows only", "Known Legit rows only", "All test rows"],
        )

        if filter_choice == "Known Fraud rows only":
            candidate_indices = np.where(y_test.values == 1)[0]
        elif filter_choice == "Known Legit rows only":
            candidate_indices = np.where(y_test.values == 0)[0]
        else:
            candidate_indices = np.arange(len(X_test))

        pos = st.slider(
            "Select position within filtered list:",
            min_value=0,
            max_value=len(candidate_indices) - 1,
            value=0,
        )
        test_idx = int(candidate_indices[pos])
        selected_row_df = X_test.iloc[[test_idx]][feature_cols]
        actual_label = "FRAUD (1)" if int(y_test.iloc[test_idx]) == 1 else "LEGIT (0)"
        st.caption(f"Showing Test row index `{test_idx}` | Amount = `${selected_row_df['Amount'].iloc[0]:.2f}`")

    else:
        uploaded = st.file_uploader(
            "Upload CSV with columns: Time, V1..V28, Amount", type=["csv"]
        )
        if uploaded is not None:
            raw_df = pd.read_csv(uploaded)
            missing = [col for col in feature_cols if col not in raw_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
                return

            input_df = raw_df[feature_cols].copy()
            batch_probs = pipeline.predict_proba(input_df)[:, 1]
            batch_preds = np.where(batch_probs >= threshold, "FRAUD", "LEGIT")

            preview_df = raw_df[["Time", "Amount"]].copy()
            preview_df["Fraud Probability"] = np.round(batch_probs, 4)
            preview_df["Decision"] = batch_preds
            st.subheader(f"Batch Results ({len(preview_df)} rows)")
            st.dataframe(preview_df, use_container_width=True)

            row_choice = st.number_input(
                "Inspect row index for SHAP explanation:",
                min_value=0,
                max_value=len(input_df) - 1,
                value=0,
                step=1,
            )
            selected_row_df = input_df.iloc[[int(row_choice)]]

    if selected_row_df is not None:
        prob = float(pipeline.predict_proba(selected_row_df)[:, 1][0])
        decision = "FRAUD" if prob >= threshold else "LEGIT"

        col1, col2, col3 = st.columns(3)
        col1.metric("Fraud Probability", f"{prob:.4f}")
        col2.metric("Decision", decision, delta=f"Threshold: {threshold:.4f}")
        if actual_label is not None:
            col3.metric("Actual Test Label", actual_label)
        else:
            col3.metric("Amount", f"${selected_row_df['Amount'].iloc[0]:.2f}")

        # Compute SHAP values for the single selected transaction
        transformed = feature_pipeline.transform(selected_row_df)
        shap_vals = explainer.shap_values(transformed)[0]
        fig = plot_single_shap_bar(shap_vals, list(transformed.columns), top_k=10)
        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "Honesty note: V1-V28 are anonymized PCA components from the original bank features, "
            "so SHAP shows which model inputs drove this risk score, not plain-English merchant reasons."
        )


def render_model_report_page(pipeline, metadata) -> None:
    """Page 2: PR curve, confusion matrix, threshold choice, and 75-fraud caveat."""
    st.header("Model Report (Untouched Test Set)")
    threshold = float(metadata["threshold"])
    feature_cols = list(metadata["raw_input_columns"])

    X_test, y_test = load_test_data()
    test_probs = pipeline.predict_proba(X_test[feature_cols])[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    precision = precision_score(y_test, test_preds, zero_division=0)
    recall = recall_score(y_test, test_preds, zero_division=0)
    f1 = f1_score(y_test, test_preds, zero_division=0)
    pr_auc = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

    st.write(f"**Saved Model:** `{metadata['model_name']}` | **Fixed Threshold:** `{threshold:.4f}`")
    st.caption("Threshold was selected strictly on Validation (Max Recall subject to Precision >= 0.80).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{precision:.4f}")
    c2.metric("Recall", f"{recall:.4f}")
    c3.metric("F1 Score", f"{f1:.4f}")
    c4.metric("PR-AUC", f"{pr_auc:.4f}")

    st.warning(
        "75-Fraud Caveat: The chronological 20% test set contains only **75 real frauds** "
        "(0.1317% of 56,962 transactions). Each single fraud changes Recall by 1.33%, so we also "
        "verified model stability using 4-fold TimeSeriesSplit CV before selecting XGBoost."
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Test Precision-Recall Curve")
        p_curve, r_curve, _ = precision_recall_curve(y_test, test_probs)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(r_curve, p_curve, linewidth=2, label=f"XGBoost (PR-AUC = {pr_auc:.4f})")
        ax.scatter([recall], [precision], color="red", s=70, zorder=5, label=f"Threshold {threshold:.4f}")
        ax.axhline(0.80, color="gray", linestyle="--", linewidth=1, label="P = 0.80 target")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Test Set PR Curve")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Test Confusion Matrix")
        cm_df = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual Legit (0)", "Actual Fraud (1)"],
            columns=["Predicted Legit (0)", "Predicted Fraud (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.write(
            f"- **Caught frauds (TP):** {tp} / {tp + fn}\n"
            f"- **Missed frauds (FN):** {fn}\n"
            f"- **False alarms (FP):** {fp} out of {tn + fp:,} legit transactions"
        )


def render_drift_demo_page() -> None:
    """Page 3: Display natural KS drift and clearly labelled SIMULATED drift results."""
    st.header("Drift Monitoring & Adaptive Retraining Demo")

    st.subheader("1. Natural Drift Check (Real Data, 8 Windows)")
    ks_plot = REPORTS_DIR / "natural_drift_ks.png"
    if ks_plot.exists():
        st.image(str(ks_plot), caption="Natural KS feature shift vs training period across 8 windows")
    st.write(
        "Honest takeaway: `V14` and `V12` show mild day/night cycles, and `V4` climbs mildly to "
        "`KS = 0.1390` in Window 8 alongside a PR-AUC dip (`0.9227` in W7 -> `0.7335` in W8)."
    )

    st.divider()
    st.subheader("2. [SIMULATED] Concept + Covariate Drift & Controlled Retraining")
    st.error(
        "SIMULATED DEMO ONLY: Drift below was injected into a copy of the test stream starting at 20% "
        "(tx 11,392). Real `data/creditcard.csv` and production `models/` were NOT altered."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Feature ADWIN (Amount)", "319 tx", delta="2 frauds seen")
    m2.metric("Rolling-20-Fraud Recall", "9,930 tx", delta="19 frauds seen")
    m3.metric("All-Tx 0/1 Error ADWIN", "Did Not Fire", delta="Fraud too rare")

    sim_table = pd.DataFrame(
        [
            {"Model": "Old XGBoost (pre-drift)", "PR-AUC": 0.1830, "Recall @ matched P": 0.0714, "Precision": 0.2500},
            {"Model": "New Candidate (retrained)", "PR-AUC": 0.6746, "Recall @ matched P": 0.7143, "Precision": 0.7407},
        ]
    )
    st.write("**[SIMULATED] Held-Out Post-Drift Comparison (28 frauds, never seen in retraining):**")
    st.dataframe(sim_table, use_container_width=True)
    st.write("**[SIMULATED] PR-AUC Difference:** `+0.4916` | **Stratified Bootstrap 95% CI:** `[+0.3350, +0.6111]`")

    log_path = REPORTS_DIR / "drift_decisions.log"
    if log_path.exists():
        st.write("**Decision Audit Log (`reports/drift_decisions.log`):**")
        st.code(log_path.read_text(encoding="utf-8"), language="text")


def main() -> None:
    """Configure Streamlit app and route between the 3 pages."""
    st.set_page_config(page_title="FraudX Dashboard", layout="wide")
    st.title("FraudX: Adaptive Fraud Detection Engine")

    pipeline, metadata, explainer = load_model_bundle()

    page = st.sidebar.radio(
        "Navigation",
        ["Try a transaction", "Model report", "Drift demo"],
    )

    if page == "Try a transaction":
        render_try_transaction_page(pipeline, metadata, explainer)
    elif page == "Model report":
        render_model_report_page(pipeline, metadata)
    else:
        render_drift_demo_page()


if __name__ == "__main__":
    main()
