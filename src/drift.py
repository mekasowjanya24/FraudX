"""Drift detection and controlled adaptive retraining (Parts A, B, C).

Part A: Natural drift check across 8 chronological windows of creditcard.csv.
Part B: [SIMULATED] Inject concept + covariate drift at 20% of the test stream,
        and compare feature-based ADWIN vs rolling-20-fraud recall monitoring.
Part C: [SIMULATED] Controlled retraining on original train+validation PLUS
        labelled stream rows before cutoff, evaluated with a 95% bootstrap CI
        for PR-AUC difference and a >= 20 fraud safety gate.
"""

from collections import deque
from datetime import datetime

import joblib
import matplotlib

# Save figures without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from river.drift import ADWIN
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.ablation_iforest import build_xgb_pipeline_for_mode
from src.baseline import load_and_split_by_time
from src.config import BASE_DIR, DATA_DIR, MODELS_DIR, RANDOM_STATE
from src.models import compute_scale_pos_weight


def verify_reproducibility(model, threshold: float, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Confirm the loaded pipeline + threshold reproduce TP=57, FP=9, FN=18 on Test."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    print("=== REPRODUCIBILITY CHECK (SAVED MODEL ON TEST) ===")
    print(f"TN={tn:,} | FP={fp} | FN={fn} | TP={tp}")
    if (tp, fp, fn) != (57, 9, 18):
        raise RuntimeError(
            f"Expected TP=57, FP=9, FN=18, but got TP={tp}, FP={fp}, FN={fn}!"
        )
    print("Verified exact match: TP=57, FP=9, FN=18.\n")


def run_part_a_natural_drift(df_sorted: pd.DataFrame, X_train_ref: pd.DataFrame, model) -> None:
    """Split full sorted dataset into 8 windows and check PR-AUC + KS drift."""
    print("==========================================")
    print("PART A: NATURAL DRIFT CHECK (REAL DATA)")
    print("==========================================")

    indices = np.array_split(np.arange(len(df_sorted)), 8)
    top_features = ["V14", "V4", "V12", "V10", "Amount"]

    window_rows = []
    ks_rows = []

    for w_idx, idx in enumerate(indices, start=1):
        w_df = df_sorted.iloc[idx]
        X_w = w_df.drop(columns=["Class"])
        y_w = w_df["Class"]

        fraud_count = int(y_w.sum())
        fraud_rate_pct = 100.0 * fraud_count / len(w_df)
        probs = model.predict_proba(X_w)[:, 1]
        pr_auc = average_precision_score(y_w, probs)
        reliability = "unreliable (<20 frauds)" if fraud_count < 20 else "ok"

        window_rows.append(
            {
                "Window": w_idx,
                "Rows": len(w_df),
                "Frauds": fraud_count,
                "Fraud %": fraud_rate_pct,
                "PR-AUC": pr_auc,
                "Status": reliability,
            }
        )

        ks_entry = {"Window": w_idx}
        for feat in top_features:
            ks_entry[feat] = float(ks_2samp(X_train_ref[feat], w_df[feat]).statistic)
        ks_rows.append(ks_entry)

    win_df = pd.DataFrame(window_rows)
    ks_df = pd.DataFrame(ks_rows)

    print(
        "8 Chronological Windows (Windows 1-6 are in-sample; "
        "Window 7 is partly in-sample ~40%; only Window 8 is out-of-sample):"
    )
    print(win_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nKS Statistic vs Training Period (0 = identical, >0.10 = notable shift):")
    print(ks_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path = reports_dir / "natural_drift_ks.png"

    fig, ax = plt.subplots(figsize=(9, 5))
    for feat in top_features:
        ax.plot(ks_df["Window"], ks_df[feat], marker="o", linewidth=2, label=feat)

    ax.axhline(0.10, color="gray", linestyle="--", linewidth=1, label="KS = 0.10 guide")
    ax.axvline(6.4, color="black", linestyle=":", linewidth=1.2, label="Train -> Test boundary")
    ax.set_title("Natural Feature Drift: KS Statistic vs Training Period (8 Windows)")
    ax.set_xlabel("Chronological Window (1 to 8)")
    ax.set_ylabel("KS Statistic")
    ax.set_xticks(range(1, 9))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved KS drift plot to: {plot_path}\n")


def inject_simulated_drift(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train_ref: pd.DataFrame,
    y_train_ref: pd.Series,
    start_fraction: float = 0.20,
):
    """Create a SIMULATED drifted copy of the test stream from start_fraction onward."""
    X_sim = X_test.copy().reset_index(drop=True)
    y_sim = y_test.copy().reset_index(drop=True)

    drift_start = int(len(X_sim) * start_fraction)

    # Compute legit training means strictly from train_ref (no test leakage)
    legit_mask_train = y_train_ref == 0
    legit_v14_mean = float(X_train_ref.loc[legit_mask_train, "V14"].mean())
    legit_v4_mean = float(X_train_ref.loc[legit_mask_train, "V4"].mean())

    # 1. [SIMULATED] Concept Drift: pull post-drift fraud V14 & V4 toward legit means
    post_fraud_mask = (X_sim.index >= drift_start) & (y_sim == 1)
    blend = 0.85
    X_sim.loc[post_fraud_mask, "V14"] = (
        (1.0 - blend) * X_sim.loc[post_fraud_mask, "V14"] + blend * legit_v14_mean
    )
    X_sim.loc[post_fraud_mask, "V4"] = (
        (1.0 - blend) * X_sim.loc[post_fraud_mask, "V4"] + blend * legit_v4_mean
    )

    # 2. [SIMULATED] Covariate Drift: scale Amount by 1.5 from drift_start onward
    X_sim.loc[drift_start:, "Amount"] = X_sim.loc[drift_start:, "Amount"] * 1.5

    return X_sim, y_sim, drift_start


def run_part_b_simulated_drift(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train_ref: pd.DataFrame,
    y_train_ref: pd.Series,
    model,
    threshold: float,
):
    """Stream the SIMULATED copy and compare ADWIN vs rolling-20-fraud recall monitor."""
    print("==========================================")
    print("PART B: [SIMULATED] DRIFT STREAM + MONITORS")
    print("==========================================")

    X_sim, y_sim, drift_start = inject_simulated_drift(
        X_test, y_test, X_train_ref, y_train_ref, start_fraction=0.20
    )

    sim_probs = model.predict_proba(X_sim)[:, 1]
    sim_preds = (sim_probs >= threshold).astype(int)

    pre_frauds = int(y_sim.iloc[:drift_start].sum())
    post_frauds = int(y_sim.iloc[drift_start:].sum())
    pre_recall = recall_score(y_sim.iloc[:drift_start], sim_preds[:drift_start], zero_division=0)
    post_recall = recall_score(y_sim.iloc[drift_start:], sim_preds[drift_start:], zero_division=0)
    recall_alert_cutoff = 0.5 * pre_recall

    print(
        f"[SIMULATED] Stream length: {len(X_sim):,} | Drift start (20%): index {drift_start:,}"
    )
    print(f"[SIMULATED] Pre-drift frauds : {pre_frauds} | Pre-drift recall : {pre_recall:.4f}")
    print(f"[SIMULATED] Post-drift frauds: {post_frauds} | Post-drift recall: {post_recall:.4f}")
    print(
        f"[SIMULATED] Rolling-20-fraud recall alert threshold (< 50% of pre-drift): "
        f"< {recall_alert_cutoff:.4f}\n"
    )

    # Monitor 1: Feature-based ADWIN on Amount (covariate drift)
    adwin_amount = ADWIN(delta=0.002)
    fired_amount_tx = None
    fired_amount_frauds = None

    # Monitor 2: Error-based ADWIN on all per-transaction 0/1 errors
    adwin_all_err = ADWIN(delta=0.002)
    fired_all_tx = None
    fired_all_frauds = None

    # Monitor 3: Label-based rolling recall over the last 20 confirmed frauds
    fraud_hits_window = deque(maxlen=20)
    fired_rolling_tx = None
    fired_rolling_frauds = None
    fired_rolling_value = None

    frauds_seen_since_drift = 0

    for idx in range(len(X_sim)):
        y_true = int(y_sim.iloc[idx])
        y_pred = int(sim_preds[idx])
        err = int(y_pred != y_true)
        amt = float(X_sim["Amount"].iloc[idx])

        if idx >= drift_start and y_true == 1:
            frauds_seen_since_drift += 1

        # Update feature-based ADWIN (Amount)
        adwin_amount.update(amt)
        if fired_amount_tx is None and idx >= drift_start and adwin_amount.drift_detected:
            fired_amount_tx = idx
            fired_amount_frauds = frauds_seen_since_drift

        # Update all-transaction error ADWIN
        adwin_all_err.update(err)
        if fired_all_tx is None and idx >= drift_start and adwin_all_err.drift_detected:
            fired_all_tx = idx
            fired_all_frauds = frauds_seen_since_drift

        # Update rolling recall over last 20 confirmed frauds
        if y_true == 1:
            fraud_hits_window.append(int(y_pred == 1))
            if (
                fired_rolling_tx is None
                and idx >= drift_start
                and len(fraud_hits_window) == 20
            ):
                rolling_rec = sum(fraud_hits_window) / 20.0
                if rolling_rec < recall_alert_cutoff:
                    fired_rolling_tx = idx
                    fired_rolling_frauds = frauds_seen_since_drift
                    fired_rolling_value = rolling_rec

    print("[SIMULATED] Drift Monitor Comparison (True drift start = tx 11,392):")
    if fired_amount_tx is not None:
        print(
            f"  1. Feature ADWIN (Amount)      : FIRED at tx {fired_amount_tx:,} | "
            f"delay = {fired_amount_tx - drift_start:,} tx, {fired_amount_frauds} frauds seen"
        )
    else:
        print("  1. Feature ADWIN (Amount)      : DID NOT FIRE")

    if fired_rolling_tx is not None:
        print(
            f"  2. Rolling-20-Fraud Recall     : FIRED at tx {fired_rolling_tx:,} "
            f"(rolling recall={fired_rolling_value:.2f}) | "
            f"delay = {fired_rolling_tx - drift_start:,} tx, {fired_rolling_frauds} frauds seen"
        )
    else:
        print("  2. Rolling-20-Fraud Recall     : DID NOT FIRE")

    if fired_all_tx is not None:
        print(
            f"  3. All-Tx 0/1 Error ADWIN      : FIRED at tx {fired_all_tx:,} | "
            f"delay = {fired_all_tx - drift_start:,} tx, {fired_all_frauds} frauds seen"
        )
    else:
        print("  3. All-Tx 0/1 Error ADWIN      : DID NOT FIRE (fraud too rare in overall error)")

    print()
    return X_sim, y_sim, drift_start


def recall_at_precision(y_true, y_scores, target_precision: float) -> tuple:
    """Find max recall on a slice subject to precision >= target_precision."""
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    p = precision[:-1]
    r = recall[:-1]

    valid = np.where(p >= target_precision)[0]
    if len(valid) == 0:
        return 0.0, 0.0
    best_idx = max(valid, key=lambda idx: (r[idx], p[idx]))
    return float(r[best_idx]), float(p[best_idx])


def bootstrap_pr_auc_diff_ci(
    y_true: np.ndarray,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple:
    """Compute stratified bootstrap 95% CI for (New PR-AUC - Old PR-AUC)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    diffs = []
    for _ in range(n_bootstrap):
        # Sample positives and negatives separately so fraud count stays constant
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])

        old_score = average_precision_score(y_true[b_idx], old_probs[b_idx])
        new_score = average_precision_score(y_true[b_idx], new_probs[b_idx])
        diffs.append(new_score - old_score)

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    return ci_low, ci_high


def run_part_c_controlled_retraining(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    X_sim: pd.DataFrame,
    y_sim: pd.Series,
    drift_start: int,
    old_model,
    old_threshold: float,
    time_mode: str,
) -> None:
    """Retrain on train+val + labelled pre-cutoff stream, then bootstrap-compare on held-out."""
    print("==========================================")
    print("PART C: [SIMULATED] CONTROLLED RETRAINING")
    print("==========================================")

    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "drift_decisions.log"

    # Split post-drift simulated stream chronologically right after half its frauds
    # so BOTH the retrain post-drift part and held-out part have >= 20 frauds
    post_fraud_positions = np.where((y_sim.values == 1) & (np.arange(len(y_sim)) >= drift_start))[0]
    mid_fraud_pos = post_fraud_positions[len(post_fraud_positions) // 2]
    eval_start = int(mid_fraud_pos) + 1

    X_stream_before_cutoff = X_sim.iloc[:eval_start]
    y_stream_before_cutoff = y_sim.iloc[:eval_start]

    X_eval = X_sim.iloc[eval_start:]
    y_eval = y_sim.iloc[eval_start:]

    pre_stream_frauds = int(y_sim.iloc[:drift_start].sum())
    post_retrain_frauds = int(y_sim.iloc[drift_start:eval_start].sum())
    eval_frauds = int(y_eval.sum())

    # New model trains on original train+validation PLUS labelled stream rows before cutoff
    X_new_train = pd.concat([X_train_full, X_stream_before_cutoff], ignore_index=True)
    y_new_train = pd.concat([y_train_full, y_stream_before_cutoff], ignore_index=True)

    print("[SIMULATED] Exact training rows for NEW model:")
    print(f"  1. Original train+val          : {len(X_train_full):,} rows ({int(y_train_full.sum())} frauds)")
    print(f"  2. Pre-drift stream (0..{drift_start:,}) : {drift_start:,} rows ({pre_stream_frauds} frauds)")
    print(
        f"  3. Post-drift before cutoff    : {eval_start - drift_start:,} rows "
        f"({post_retrain_frauds} frauds)"
    )
    print(
        f"  = Total NEW training set       : {len(X_new_train):,} rows "
        f"({int(y_new_train.sum())} frauds)"
    )
    print(
        f"[SIMULATED] Held-out post-drift slice ({eval_start:,}..{len(X_sim):,}): "
        f"{len(X_eval):,} rows ({eval_frauds} frauds, never used in training)\n"
    )

    spw_new = compute_scale_pos_weight(y_new_train)
    new_model = build_xgb_pipeline_for_mode(time_mode, spw_new)
    new_model.fit(X_new_train, y_new_train)

    # Evaluate Old vs New on the held-out SIMULATED post-drift slice
    old_probs = old_model.predict_proba(X_eval)[:, 1]
    old_preds = (old_probs >= old_threshold).astype(int)
    old_pr_auc = float(average_precision_score(y_eval, old_probs))
    old_prec = float(precision_score(y_eval, old_preds, zero_division=0))
    old_rec = float(recall_score(y_eval, old_preds, zero_division=0))

    new_probs = new_model.predict_proba(X_eval)[:, 1]
    new_pr_auc = float(average_precision_score(y_eval, new_probs))

    target_prec = old_prec if old_prec > 0 else 0.80
    new_rec_at_prec, new_matched_prec = recall_at_precision(y_eval, new_probs, target_prec)

    pr_auc_diff = new_pr_auc - old_pr_auc
    ci_low, ci_high = bootstrap_pr_auc_diff_ci(
        y_eval.values, old_probs, new_probs, n_bootstrap=1000, seed=RANDOM_STATE
    )

    print("[SIMULATED] Held-Out Post-Drift Comparison:")
    print(
        f"  Old Model: PR-AUC={old_pr_auc:.4f} | Precision={old_prec:.4f} | Recall={old_rec:.4f}"
    )
    print(
        f"  New Model: PR-AUC={new_pr_auc:.4f} | Recall at Precision>={target_prec:.4f}: "
        f"{new_rec_at_prec:.4f} (Precision={new_matched_prec:.4f})"
    )
    print(
        f"  PR-AUC Difference (New - Old): {pr_auc_diff:+.4f} "
        f"| Bootstrap 95% CI: [{ci_low:+.4f}, {ci_high:+.4f}]"
    )

    # Deployment gate: CI lower bound > 0 AND held-out slice has >= 20 frauds
    min_frauds_required = 20
    ci_positive = ci_low > 0.0
    enough_frauds = eval_frauds >= min_frauds_required

    if ci_positive and enough_frauds:
        decision = "DEPLOYED"
        reason = (
            f"Bootstrap 95% CI lower bound ({ci_low:+.4f}) > 0 AND "
            f"held-out slice has {eval_frauds} >= {min_frauds_required} frauds."
        )
    else:
        decision = "REJECTED"
        reasons = []
        if not ci_positive:
            reasons.append(f"Bootstrap 95% CI lower bound ({ci_low:+.4f}) <= 0")
        if not enough_frauds:
            reasons.append(f"held-out slice has {eval_frauds} frauds (< {min_frauds_required})")
        reason = "; ".join(reasons)

    print(f"\n[SIMULATED] Deployment Gate Decision: {decision}")
    print(f"Reason: {reason}")

    # Log every step cleanly to drift_decisions.log
    timestamp = datetime.now().isoformat(timespec="seconds")
    log_lines = [
        (
            f"[{timestamp}] [SIMULATED] RETRAINED candidate XGBoost on "
            f"{len(X_new_train)} rows (orig train+val={len(X_train_full)} + "
            f"pre-cutoff stream={len(X_stream_before_cutoff)}, total frauds={int(y_new_train.sum())})."
        ),
        (
            f"[{timestamp}] [SIMULATED] COMPARED on {len(X_eval)} held-out post-drift rows "
            f"({eval_frauds} frauds): Old PR-AUC={old_pr_auc:.4f} (Rec={old_rec:.4f} @ P={old_prec:.4f}) "
            f"vs New PR-AUC={new_pr_auc:.4f} (Rec={new_rec_at_prec:.4f} @ P>={target_prec:.4f}); "
            f"Diff={pr_auc_diff:+.4f}, 95% CI=[{ci_low:+.4f}, {ci_high:+.4f}]."
        ),
        f"[{timestamp}] [SIMULATED] {decision}: {reason}",
    ]
    with open(log_path, "w", encoding="utf-8") as f:
        for line in log_lines:
            f.write(line + "\n")

    print(f"Logged decisions to: {log_path}")


def main() -> None:
    """Run reproducibility check, natural drift, simulated drift + monitors, and retraining."""
    data_path = DATA_DIR / "creditcard.csv"
    df = pd.read_csv(data_path).sort_values("Time").reset_index(drop=True)

    X_train_full, X_test, y_train_full, y_test = load_and_split_by_time(data_path)

    saved_model = joblib.load(MODELS_DIR / "xgb_fraud_pipeline.joblib")
    metadata = joblib.load(MODELS_DIR / "model_metadata.joblib")
    saved_threshold = float(metadata["threshold"])
    time_mode = metadata.get("time_mode", "with_hour_of_day")

    print(f"Loaded saved model: {metadata['model_name']} | Threshold: {saved_threshold:.4f}\n")

    # 1. Confirm saved pipeline + threshold still reproduce TP=57, FP=9, FN=18
    verify_reproducibility(saved_model, saved_threshold, X_test, y_test)

    # 2. Part A: Natural drift check across 8 windows
    run_part_a_natural_drift(df, X_train_full, saved_model)

    # 3. Part B: [SIMULATED] drift at 20% + feature ADWIN vs rolling-20-fraud monitor
    X_sim, y_sim, drift_start = run_part_b_simulated_drift(
        X_test, y_test, X_train_full, y_train_full, saved_model, saved_threshold
    )

    # 4. Part C: [SIMULATED] controlled retraining + bootstrap 95% CI gate
    run_part_c_controlled_retraining(
        X_train_full,
        y_train_full,
        X_sim,
        y_sim,
        drift_start,
        saved_model,
        saved_threshold,
        time_mode,
    )


if __name__ == "__main__":
    main()
