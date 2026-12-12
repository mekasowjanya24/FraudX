"""Interactive Streamlit dashboard for the FraudX Adaptive Fraud Detection Engine.

Pages (via top tabs for desktop and phone-width responsiveness):
1. Live Transaction Lab : Gauge, APPROVED/FLAGGED card, What-if sliders, Plotly SHAP bar.
2. Threshold Playground : Interactive threshold slider, PR curve, confusion matrix, cost curve.
3. Drift Story          : [SIMULATED] drift replay slider, monitor timelines, retrain card.

Works from committed files (data/sample_test.csv + reports/drift_replay.csv) in
Demo mode when full data/creditcard.csv is not present. Never logs raw features.
"""

from pathlib import Path
import sys

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR, RANDOM_STATE

REPORTS_DIR = BASE_DIR / "reports"
SAMPLE_TEST_PATH = DATA_DIR / "sample_test.csv"
TEST_SCORES_PATH = REPORTS_DIR / "test_scores.csv"
DRIFT_REPLAY_PATH = REPORTS_DIR / "drift_replay.csv"
GITHUB_REPO_URL = "https://github.com/your-username/FraudX"

# Consistent FraudX palette
COLOR_APPROVED = "#16a34a"
COLOR_FLAGGED = "#dc2626"
COLOR_PRIMARY = "#2563eb"
COLOR_ACCENT = "#f59e0b"


@st.cache_resource
def load_model_bundle():
    """Load saved XGBoost pipeline, threshold metadata, and SHAP explainer once."""
    pipeline = joblib.load(MODELS_DIR / "xgb_fraud_pipeline.joblib")
    metadata = joblib.load(MODELS_DIR / "model_metadata.joblib")
    explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
    return pipeline, metadata, explainer


@st.cache_data
def load_test_data():
    """Load full 20% test split if creditcard.csv exists, else committed sample_test.csv."""
    full_csv = DATA_DIR / "creditcard.csv"
    if full_csv.exists():
        _, X_test, _, y_test = load_and_split_by_time(full_csv)
        return X_test.reset_index(drop=True), y_test.reset_index(drop=True), False

    if not SAMPLE_TEST_PATH.exists():
        raise FileNotFoundError(
            "Neither data/creditcard.csv nor data/sample_test.csv was found."
        )

    sample_df = pd.read_csv(SAMPLE_TEST_PATH)
    X_sample = sample_df.drop(columns=["Class"]).reset_index(drop=True)
    y_sample = sample_df["Class"].reset_index(drop=True)
    return X_sample, y_sample, True


@st.cache_data
def load_test_scores() -> pd.DataFrame:
    """Load precomputed probabilities for all 56,962 chronological test rows."""
    return pd.read_csv(TEST_SCORES_PATH)


@st.cache_data
def load_drift_replay() -> pd.DataFrame:
    """Load committed simulated drift replay timeline."""
    return pd.read_csv(DRIFT_REPLAY_PATH)


def build_probability_gauge(prob: float, threshold: float) -> go.Figure:
    """Create a Plotly gauge showing fraud probability and the fixed threshold."""
    is_flagged = prob >= threshold
    bar_color = COLOR_FLAGGED if is_flagged else COLOR_APPROVED

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100.0, 2),
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": f"Fraud Probability (Threshold: {threshold * 100:.2f}%)", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, threshold * 100.0], "color": "#dcfce7"},
                    {"range": [threshold * 100.0, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def build_shap_bar_chart(shap_vals: np.ndarray, feature_names: list, top_k: int = 10) -> go.Figure:
    """Build a horizontal Plotly bar chart for the top-k SHAP contributions."""
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    top_idx = top_idx[::-1]

    names = [feature_names[i] for i in top_idx]
    vals = [float(shap_vals[i]) for i in top_idx]
    colors = [COLOR_FLAGGED if v > 0 else COLOR_PRIMARY for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.0, line_width=1, line_color="#374151")
    fig.update_layout(
        title=f"Top {top_k} SHAP Drivers (Log-Odds)",
        xaxis_title="SHAP Value (Red = toward Fraud, Blue = toward Legit)",
        yaxis_title="",
        height=360,
        margin=dict(l=20, r=40, t=45, b=40),
    )
    return fig


def build_confusion_heatmap(tn: int, fp: int, fn: int, tp: int) -> go.Figure:
    """Create a Plotly confusion matrix heatmap."""
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN: {tn:,}", f"FP: {fp:,}"],
        [f"FN: {fn:,}", f"TP: {tp:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Legit (0)", "Predicted Fraud (1)"],
            y=["Actual Legit (0)", "Actual Fraud (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title="Confusion Matrix at Selected Threshold",
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
        yaxis={"autorange": "reversed"},
    )
    return fig


def build_pr_curve_figure(
    y_test: pd.Series,
    test_probs: np.ndarray,
    pr_auc: float,
    slider_thresh: float,
    slider_recall: float,
    slider_prec: float,
    chosen_thresh: float,
    chosen_recall: float,
    chosen_prec: float,
) -> go.Figure:
    """Plot the PR curve with both the fixed chosen threshold and the moving slider dot."""
    p_curve, r_curve, _ = precision_recall_curve(y_test, test_probs)

    # Downsample long PR curve cleanly for snappy browser rendering
    if len(r_curve) > 800:
        step = max(1, len(r_curve) // 800)
        r_plot = np.append(r_curve[::step], r_curve[-1])
        p_plot = np.append(p_curve[::step], p_curve[-1])
    else:
        r_plot, p_plot = r_curve, p_curve

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=r_plot,
            y=p_plot,
            mode="lines",
            name=f"PR Curve (PR-AUC={pr_auc:.4f})",
            line={"color": COLOR_PRIMARY, "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[chosen_recall],
            y=[chosen_prec],
            mode="markers",
            name=f"Saved Threshold ({chosen_thresh:.4f})",
            marker={"color": COLOR_ACCENT, "size": 12, "symbol": "star"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[slider_recall],
            y=[slider_prec],
            mode="markers",
            name=f"Slider Threshold ({slider_thresh:.2f})",
            marker={"color": COLOR_FLAGGED, "size": 12, "symbol": "circle"},
        )
    )
    fig.add_hline(y=0.80, line_dash="dash", line_color="#6b7280", annotation_text="P = 0.80")
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis={"range": [0, 1.02]},
        yaxis={"range": [0, 1.05]},
        height=350,
        margin=dict(l=20, r=20, t=45, b=35),
        legend={"orientation": "h", "y": -0.22},
    )
    return fig


def build_cost_curve_figure(
    thresholds: np.ndarray,
    costs: np.ndarray,
    slider_thresh: float,
    slider_cost: float,
    best_thresh: float,
    best_cost: float,
) -> go.Figure:
    """Plot total expected error cost across thresholds."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=costs,
            mode="lines",
            name="Total Error Cost",
            line={"color": COLOR_PRIMARY, "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[best_thresh],
            y=[best_cost],
            mode="markers",
            name=f"Cheapest ({best_thresh:.2f})",
            marker={"color": COLOR_APPROVED, "size": 12, "symbol": "diamond"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[slider_thresh],
            y=[slider_cost],
            mode="markers",
            name=f"Slider ({slider_thresh:.2f})",
            marker={"color": COLOR_FLAGGED, "size": 11, "symbol": "circle"},
        )
    )
    fig.update_layout(
        title="Total Cost vs Decision Threshold",
        xaxis_title="Decision Threshold",
        yaxis_title="Total Cost (FN_cost * FN + FP_cost * FP)",
        height=320,
        margin=dict(l=20, r=20, t=45, b=35),
        legend={"orientation": "h", "y": -0.25},
    )
    return fig


def build_drift_replay_figure(replay_df: pd.DataFrame, play_tx: int) -> go.Figure:
    """Plot rolling-20-fraud recall up to play_tx with simulated monitor milestones."""
    visible = replay_df[replay_df["tx_idx"] <= play_tx].dropna(subset=["rolling_recall"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=visible["tx_idx"],
            y=visible["rolling_recall"],
            mode="lines+markers",
            name="Rolling-20-Fraud Recall",
            line={"color": COLOR_PRIMARY, "width": 2.5},
            marker={"size": 5},
        )
    )
    fig.add_hline(
        y=0.8333,
        line_dash="dot",
        line_color=COLOR_APPROVED,
        annotation_text="Pre-drift recall (0.8333)",
    )
    fig.add_hline(
        y=0.4167,
        line_dash="dash",
        line_color=COLOR_FLAGGED,
        annotation_text="Alert cutoff (< 0.4167)",
    )

    # Mark drift start and monitor triggers as play_tx passes them
    if play_tx >= 11392:
        fig.add_vline(x=11392, line_dash="dash", line_color="#111827", annotation_text="Drift Start (11,392)")
    if play_tx >= 11711:
        fig.add_vline(x=11711, line_dash="dot", line_color=COLOR_ACCENT, annotation_text="ADWIN Amount (11,711)")
    if play_tx >= 21322:
        fig.add_vline(x=21322, line_dash="dot", line_color=COLOR_FLAGGED, annotation_text="Rolling Recall Alert (21,322)")

    fig.update_layout(
        title="[SIMULATED] Rolling-20-Fraud Recall Over Stream Time",
        xaxis_title="Stream Transaction Index",
        yaxis_title="Rolling Recall",
        xaxis={"range": [0, 57500]},
        yaxis={"range": [0, 1.05]},
        height=370,
        margin=dict(l=20, r=20, t=45, b=35),
    )
    return fig


def render_decision_card(prob: float, threshold: float, actual_label: str, is_edited: bool) -> None:
    """Render a large green APPROVED or red FLAGGED status card."""
    is_flagged = prob >= threshold
    bg = "#fef2f2" if is_flagged else "#f0fdf4"
    border = COLOR_FLAGGED if is_flagged else COLOR_APPROVED
    title = "FLAGGED" if is_flagged else "APPROVED"
    subtitle = (
        f"Score {prob:.4f} >= threshold {threshold:.4f}"
        if is_flagged
        else f"Score {prob:.4f} < threshold {threshold:.4f}"
    )
    status_note = "Edited copy (what-if)" if is_edited else f"Original row ({actual_label})"

    st.markdown(
        f"""
        <div style="background:{bg};border:2px solid {border};border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:28px;font-weight:700;color:{border};">{title}</div>
            <div style="font-size:15px;color:#1f2937;margin-top:4px;">{subtitle}</div>
            <div style="font-size:13px;color:#4b5563;margin-top:4px;">{status_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_1_live_lab(pipeline, metadata, explainer, X_test, y_test, is_demo: bool) -> None:
    """PAGE 1: Live Transaction Lab."""
    st.subheader("Live Transaction Lab")
    if is_demo:
        st.info(
            "Demo sample: 75 frauds + 425 legit. Fraud is over-represented here; "
            "real test metrics are on the Threshold page."
        )
    threshold = float(metadata["threshold"])
    feature_cols = list(metadata["raw_input_columns"])
    feature_pipeline = pipeline[:-1]

    fraud_indices = np.where(y_test.values == 1)[0]
    legit_indices = np.where(y_test.values == 0)[0]

    if "lab_row_idx" not in st.session_state:
        st.session_state.lab_row_idx = int(fraud_indices[0])

    # Controls: pick a real transaction or click "Surprise me"
    c1, c2 = st.columns([2, 1])
    with c1:
        pick_mode = st.selectbox(
            "Pick a real transaction",
            ["Random Fraud", "Random Legit", "Search by row index"],
        )
    with c2:
        st.write("")
        if st.button("Surprise me", use_container_width=True):
            rng = np.random.default_rng()
            st.session_state.lab_row_idx = int(rng.integers(0, len(X_test)))

    if pick_mode == "Random Fraud":
        if st.button("Pick another random fraud"):
            rng = np.random.default_rng()
            st.session_state.lab_row_idx = int(rng.choice(fraud_indices))
        elif y_test.iloc[st.session_state.lab_row_idx] != 1:
            st.session_state.lab_row_idx = int(fraud_indices[0])
    elif pick_mode == "Random Legit":
        if st.button("Pick another random legit"):
            rng = np.random.default_rng()
            st.session_state.lab_row_idx = int(rng.choice(legit_indices))
        elif y_test.iloc[st.session_state.lab_row_idx] != 0:
            st.session_state.lab_row_idx = int(legit_indices[0])
    else:
        chosen_idx = st.number_input(
            "Search by test row index",
            min_value=0,
            max_value=len(X_test) - 1,
            value=int(st.session_state.lab_row_idx),
            step=1,
        )
        st.session_state.lab_row_idx = int(chosen_idx)

    row_idx = int(st.session_state.lab_row_idx)
    base_row = X_test.iloc[[row_idx]][feature_cols].copy()
    actual_label = "Actual: FRAUD (1)" if int(y_test.iloc[row_idx]) == 1 else "Actual: LEGIT (0)"
    st.caption(f"Selected test row `{row_idx}` ({actual_label})")

    # What-if sliders for top features (edits a copy only)
    st.markdown("**What-if explorer: edits a copy, not real data.**")
    base_hour = float((base_row["Time"].iloc[0] % 86400.0) / 3600.0)

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        v14 = st.slider("V14", -20.0, 10.0, float(np.clip(base_row["V14"].iloc[0], -20.0, 10.0)), 0.1, key=f"v14_{row_idx}")
        v4 = st.slider("V4", -6.0, 14.0, float(np.clip(base_row["V4"].iloc[0], -6.0, 14.0)), 0.1, key=f"v4_{row_idx}")
        v12 = st.slider("V12", -20.0, 8.0, float(np.clip(base_row["V12"].iloc[0], -20.0, 8.0)), 0.1, key=f"v12_{row_idx}")
    with s_col2:
        v10 = st.slider("V10", -20.0, 10.0, float(np.clip(base_row["V10"].iloc[0], -20.0, 10.0)), 0.1, key=f"v10_{row_idx}")
        amount = st.slider("Amount", 0.0, 2500.0, float(np.clip(base_row["Amount"].iloc[0], 0.0, 2500.0)), 1.0, key=f"amt_{row_idx}")
        hour_val = st.slider("hour of day", 0.0, 24.0, round(base_hour, 2), 0.25, key=f"hr_{row_idx}")

    # Apply slider edits onto a copy of the row
    edited_row = base_row.copy()
    edited_row["V14"] = v14
    edited_row["V4"] = v4
    edited_row["V12"] = v12
    edited_row["V10"] = v10
    edited_row["Amount"] = amount
    edited_row["Time"] = hour_val * 3600.0

    is_edited = not np.allclose(edited_row.values, base_row.values, atol=0.15)
    prob = float(pipeline.predict_proba(edited_row)[:, 1][0])

    top_left, top_right = st.columns([1.2, 1])
    with top_left:
        st.plotly_chart(build_probability_gauge(prob, threshold), use_container_width=True)
    with top_right:
        st.write("")
        render_decision_card(prob, threshold, actual_label, is_edited)

    # Live SHAP horizontal bar chart
    transformed = feature_pipeline.transform(edited_row)
    shap_vals = explainer.shap_values(transformed)[0]
    st.plotly_chart(build_shap_bar_chart(shap_vals, list(transformed.columns), top_k=10), use_container_width=True)
    st.caption(
        "How to read this: Each bar shows how much a feature pushed the model's log-odds score "
        "toward FRAUD (red, right) or LEGIT (blue, left). Honest note: V1-V28 are anonymized PCA "
        "components from the original bank fields, so SHAP shows which inputs drove the risk score "
        "rather than human-readable merchant or location labels."
    )


def render_page_2_threshold_playground(metadata) -> None:
    """PAGE 2: Threshold Playground (reads ONLY reports/test_scores.csv)."""
    st.subheader("Threshold Playground")
    st.info("This page is for exploration. The final threshold was chosen on validation data, not here.")
    st.warning(
        "75-Fraud Caveat: The full 20% chronological test set (56,962 rows) contains only "
        "75 frauds, so each single fraud changes Recall by 1.33%."
    )

    chosen_thresh = float(metadata["threshold"])
    scores_df = load_test_scores()
    y_test = scores_df["true_label"]
    test_probs = scores_df["fraud_probability"].values

    if "thresh_slider" not in st.session_state:
        st.session_state.thresh_slider = round(chosen_thresh, 4)

    s1, s2 = st.columns([3, 1])
    with s1:
        slider_thresh = st.slider(
            "Explore decision threshold",
            min_value=0.01,
            max_value=0.99,
            value=float(st.session_state.thresh_slider),
            step=0.01,
        )
        st.session_state.thresh_slider = slider_thresh
    with s2:
        st.write("")
        if st.button("Reset to 0.2682", use_container_width=True):
            st.session_state.thresh_slider = round(chosen_thresh, 4)
            st.rerun()

    preds = (test_probs >= slider_thresh).astype(int)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    pr_auc = average_precision_score(y_test, test_probs)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Precision", f"{prec:.4f}")
    m2.metric("Recall", f"{rec:.4f}")
    m3.metric("F1 Score", f"{f1:.4f}")
    m4.metric("Caught Frauds (TP)", f"{tp} / {tp + fn}")
    m5.metric("False Alarms (FP)", f"{fp:,}")

    # Chosen threshold stats for PR curve marker
    chosen_preds = (test_probs >= chosen_thresh).astype(int)
    chosen_prec = precision_score(y_test, chosen_preds, zero_division=0)
    chosen_rec = recall_score(y_test, chosen_preds, zero_division=0)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(build_confusion_heatmap(int(tn), int(fp), int(fn), int(tp)), use_container_width=True)
    with c_right:
        st.plotly_chart(
            build_pr_curve_figure(
                y_test,
                test_probs,
                pr_auc,
                slider_thresh,
                rec,
                prec,
                chosen_thresh,
                chosen_rec,
                chosen_prec,
            ),
            use_container_width=True,
        )

    # Cost simulator (no currency symbols)
    st.divider()
    st.markdown("### Cost Simulator")
    cost_c1, cost_c2 = st.columns(2)
    with cost_c1:
        cost_fn = st.number_input("Cost of a missed fraud", min_value=0.0, value=120.0, step=10.0)
    with cost_c2:
        cost_fp = st.number_input("Cost of a false alarm", min_value=0.0, value=10.0, step=1.0)

    grid = np.linspace(0.01, 0.99, 99)
    total_costs = []
    y_arr = y_test.values
    for t in grid:
        p_t = (test_probs >= t).astype(int)
        _, fp_t, fn_t, _ = confusion_matrix(y_arr, p_t).ravel()
        total_costs.append(fn_t * cost_fn + fp_t * cost_fp)

    total_costs_arr = np.array(total_costs)
    best_idx = int(np.argmin(total_costs_arr))
    best_thresh = float(grid[best_idx])
    best_cost = float(total_costs_arr[best_idx])
    slider_cost = float(fn * cost_fn + fp * cost_fp)

    cm1, cm2 = st.columns(2)
    cm1.metric("Total Cost at Slider", f"{slider_cost:,.1f}")
    cm2.metric("Cheapest Threshold", f"{best_thresh:.2f}", delta=f"Cost: {best_cost:,.1f}")

    st.plotly_chart(
        build_cost_curve_figure(grid, total_costs_arr, slider_thresh, slider_cost, best_thresh, best_cost),
        use_container_width=True,
    )


def render_page_3_drift_story() -> None:
    """PAGE 3: Drift Story."""
    st.subheader("Drift Story")
    st.error(
        "SIMULATED DRIFT DEMO ONLY: Concept drift (V14 & V4 shifted toward legit values) and "
        "covariate drift (Amount scaled x1.5) were injected into a copy of the test stream from "
        "tx 11,392 onward. Real creditcard.csv and saved production models were NOT modified."
    )

    replay_df = load_drift_replay()

    play_tx = st.slider(
        "Play stream timeline (transaction index)",
        min_value=0,
        max_value=int(replay_df["tx_idx"].max()),
        value=int(replay_df["tx_idx"].max()),
        step=500,
    )

    # Status cards reflecting what has happened up to play_tx
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("True Drift Start", "tx 11,392", delta="Active" if play_tx >= 11392 else "Not yet")
    s2.metric(
        "Feature ADWIN (Amount)",
        "tx 11,711" if play_tx >= 11711 else "Watching...",
        delta="319 tx delay (2 frauds)" if play_tx >= 11711 else "Waiting",
    )
    s3.metric(
        "Rolling-20-Fraud Recall",
        "tx 21,322" if play_tx >= 21322 else "Watching...",
        delta="9,930 tx delay (19 frauds)" if play_tx >= 21322 else "Waiting",
    )
    s4.metric("All-Tx 0/1 Error ADWIN", "Did Not Fire", delta="Fraud too rare in global error")

    st.plotly_chart(build_drift_replay_figure(replay_df, play_tx), use_container_width=True)

    # Clean Retrain Decision Card
    st.markdown("### [SIMULATED] Controlled Retraining Decision")
    st.markdown(
        """
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:16px;">
            <div style="font-size:18px;font-weight:700;color:#16a34a;">SIMULATED DECISION: DEPLOYED</div>
            <p style="margin:8px 0;color:#1f2937;">
                Candidate retrained on <b>251,905 rows</b> (original train+val 227,845 + pre-cutoff labelled stream 24,060)
                and evaluated on <b>32,902 held-out post-drift rows</b> (<b>28 frauds</b>, never used in training).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3 = st.columns(3)
    r1.metric("Old Model PR-AUC", "0.1830", delta="Recall 0.0714 @ P=0.25")
    r2.metric("New Candidate PR-AUC", "0.6746", delta="Recall 0.7143 @ P>=0.25")
    r3.metric("PR-AUC Gain (95% CI)", "+0.4916", delta="[+0.3350, +0.6111]")

    st.caption(
        "Caveats: (1) Drift was artificially injected (SIMULATED); (2) rolling recall and retraining "
        "assume immediate fraud labels, whereas real chargebacks arrive days/weeks later; "
        "(3) the held-out post-drift slice has 28 frauds (passing our >= 20 fraud safety gate)."
    )


def main() -> None:
    """Configure page chrome, load cached artifacts, and render the 3 tabs."""
    st.set_page_config(page_title="FraudX Dashboard", page_icon="🛡️", layout="wide")

    st.title("FraudX: Adaptive Fraud Detection Engine")
    st.markdown(
        f"Leakage-free classic ML credit card fraud detector with SHAP explanations, cost-aware "
        f"threshold exploration, and drift monitoring. &nbsp;|&nbsp; "
        f"[GitHub Repo]({GITHUB_REPO_URL})"
    )

    pipeline, metadata, explainer = load_model_bundle()
    X_test, y_test, is_demo = load_test_data()

    tab1, tab2, tab3 = st.tabs(
        ["Live Transaction Lab", "Threshold Playground", "Drift Story"]
    )

    with tab1:
        render_page_1_live_lab(pipeline, metadata, explainer, X_test, y_test, is_demo)
    with tab2:
        render_page_2_threshold_playground(metadata)
    with tab3:
        render_page_3_drift_story()

    st.divider()
    st.caption(
        "Dataset credit: Machine Learning Group at Université Libre de Bruxelles (ULB) & Worldline "
        "(Andrea Dal Pozzolo et al.), Credit Card Fraud Detection."
    )


if __name__ == "__main__":
    main()
