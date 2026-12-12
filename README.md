# FraudX: Adaptive Fraud Detection Engine (Classic ML)

## Problem Statement
Credit card fraud is rare, costly, and constantly changing. Because legitimate purchases outnumber fraud by roughly **578 to 1**, a naive model can reach **99.87% accuracy** while catching **zero frauds**. FraudX is an end-to-end, leakage-free classic ML system designed to:
1. Maximize fraud detection (**PR-AUC, Recall, Precision, F1**) under strict chronological train/validation/test splits.
2. Tune a business-driven probability threshold (`Precision >= 0.80`) on validation only.
3. Explain predictions using **SHAP** (`TreeExplainer`).
4. Monitor feature/label drift (`river` ADWIN + rolling-20-fraud recall) and gate candidate model updates with a **stratified bootstrap 95% confidence interval** and minimum fraud-count safety checks.
5. Serve real-time predictions via **FastAPI** and an interactive **Streamlit** dashboard.

---

## Dataset
- **Source:** [Kaggle Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Credit:** Dataset collected and provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) and Worldline (Andrea Dal Pozzolo et al.).
- **Not committed:** `data/creditcard.csv` (150.8 MB) is excluded via `.gitignore`. Download it and place it at `data/creditcard.csv`.
- **Stats (from `reports/results.md`):**
  - **Shape:** `284,807` rows x `31` columns (`Time`, `V1`–`V28` PCA features, `Amount`, `Class`)
  - **Class balance:** `284,315` Legit (`0`) vs `492` Fraud (`1`, **`0.1727%`**)
  - **Missing values:** `0`
  - **Chronological splits (no shuffling, no leakage):**
    - Train (first 64%): `182,276` rows (`365` frauds)
    - Validation (next 16%): `45,569` rows (`52` frauds)
    - Test (last 20%): `56,962` rows (`75` frauds, `0.1317%`)

---

## Architecture

```mermaid
flowchart LR
    Raw["Raw CSV (data/creditcard.csv)"] --> Split["Chronological Split (64% Train / 16% Val / 20% Test)"]
    Split --> Pipe["Pipeline: to_hour_of_day -> RobustScaler(Amount, hour_of_day) -> XGBoost"]
    Pipe --> Val["Validation Threshold Tuning (Max Recall @ P >= 0.80 -> 0.2682)"]
    Val --> Artifacts["Saved Artifacts (models/*.joblib)"]
    Artifacts --> SHAP["SHAP TreeExplainer (reports/)"]
    Artifacts --> Drift["Drift Monitors (ADWIN + Rolling-20 Recall -> Bootstrap Gate)"]
    Artifacts --> API["FastAPI Service (app/api.py)"]
    Artifacts --> UI["Streamlit Dashboard (app/dashboard.py)"]
```

---

## Pipeline in Order
1. **Exploratory Data Analysis (`src/eda.py`):** Checks shape, class imbalance, missing values, and `log(1 + Amount)` distributions without modifying data.
2. **Chronological Split & Baselines (`src/baseline.py`):** Sorts by `Time`, proves the accuracy trap with `DummyClassifier`, and fits `LogisticRegression(class_weight='balanced')` inside a `Pipeline` with `RobustScaler`.
3. **Model Comparison (`src/models.py`):** Compares `LogisticRegression (balanced)`, `LogisticRegression + SMOTE` (inside `imblearn` `Pipeline` after `RobustScaler`), `RandomForest (balanced_subsample)`, and `XGBoost (scale_pos_weight)` on Validation.
4. **Threshold Tuning & Time-Series CV (`src/threshold.py`):** Plots Validation PR curves, finds optimal thresholds (`Max Recall` with `Precision >= 0.80`, and `Max F1`), and runs 4-fold `TimeSeriesSplit` CV on `train+val`.
5. **Time Ablation & Isolation Forest (`src/ablation_iforest.py`):** Compares `with_time`, `without_time`, and `with_hour_of_day` via 4-fold `TimeSeriesSplit` CV; selects `with_hour_of_day`, re-tunes threshold (`0.2682`), retrains, saves artifacts to `models/`, and evaluates unsupervised `IsolationForest`.
6. **Explainability (`src/explain.py`):** Generates global top-15 SHAP summary and per-transaction waterfall plots (3 true positives + 1 false alarm).
7. **Drift Detection & Controlled Retraining (`src/drift.py`):** Checks natural KS drift across 8 windows, runs a **`[SIMULATED]`** drift stream at 20% (`tx 11,392`), compares Feature ADWIN vs Rolling-20-Fraud Recall, and gates candidate retraining with a 95% bootstrap CI and `>= 20` fraud rule.
8. **Results Verification (`src/make_results.py`):** Re-computes and reads saved artifacts/logs to generate `reports/results.md`.
9. **Serving & Tests (`app/api.py`, `app/dashboard.py`, `tests/`):** FastAPI REST endpoints + Streamlit 3-page UI + pytest verification.

---

## Results (Copied from `reports/results.md`)

### Test Set Performance (Saved Model: `XGBoost (with_hour_of_day)`)
| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Always Legit) | - | 0.9987 | 0.0000 | 0.0000 | 0.0000 | 0.0013 |
| Logistic Regression (balanced) | 0.5000 | 0.9845 | 0.0711 | 0.8933 | 0.1318 | 0.7622 |
| **XGBoost (with_hour_of_day) (Final)** | **0.2682** | **0.9995** | **0.8636** | **0.7600** | **0.8085** | **0.7996** |

- **Final Test Confusion Matrix:** `TN = 56,878`, `FP = 9`, `FN = 18`, `TP = 57`
- **4-Fold `TimeSeriesSplit` CV (XGBoost `with_hour_of_day`):** Mean PR-AUC = **`0.7721`**, Std = **`0.0533`** (vs `with_time` `0.7713 ± 0.0539`, `without_time` `0.7670 ± 0.0454`)
- **Unsupervised Isolation Forest:** Validation PR-AUC = `0.0288`, Test PR-AUC = `0.0418`
- **Natural Drift:** Window 7 (partly in-sample, ~40% in train; `56` frauds) PR-AUC = `0.9227`, `V4` KS = `0.1224`; Window 8 (fully out-of-sample; `38` frauds) PR-AUC = `0.7335`, `V4` KS = `0.1390`
- **`[SIMULATED]` Retraining Gate (`reports/drift_decisions.log`):** On `28` held-out post-drift frauds, Old PR-AUC = `0.1830` (`Recall = 0.0714` at `Precision = 0.2500`) vs New PR-AUC = `0.6746` (`Recall = 0.7143` at `Precision >= 0.2500`), Diff = `+0.4916`, Stratified Bootstrap 95% CI = `[+0.3350, +0.6111]` → `DEPLOYED` (in simulation only).

### Honest Evaluation Caveats
- **Only 75 test frauds:** The 20% chronological test set contains just **75 frauds**, so each single fraud changes Recall by **`1.33%`**.
- **Validation-tuned threshold on retrained model:** Threshold was tuned on validation for a model trained on train only, then applied to the model retrained on train+validation.
- **Test set evaluated across iterations:** While `X_test` was never used to fit weights or tune thresholds (`0.2682` came strictly from Validation), it was evaluated after model selection (`src/models.py`, `src/threshold.py`, `src/ablation_iforest.py`). In production, a completely fresh post-development holdout period is required before release.
- **CV Variance (`± 0.0533`):** Across the 4 chronological folds, fraud counts vary (`52` to `102` per validation fold), so PR-AUC naturally fluctuates across time windows.

---

## How to Run

### 1. Install dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Run training, explainability, and results generation
```powershell
python -m src.eda
python -m src.ablation_iforest
python -m src.explain
python -m src.drift
python -m src.make_results
```
*(Or on Windows PowerShell: `.\run.ps1 train` and `.\run.ps1 test`, or `make train` / `make test` if `make` is installed.)*

### 3. Run the FastAPI server
```powershell
python -m uvicorn app.api:app --reload
```
Open Swagger docs at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit dashboard
```powershell
python -m streamlit run app/dashboard.py
```

### 5. Run the test suite
```powershell
python -m pytest -v
```

---

## Limitations and Honest Notes
- **Anonymized PCA features (`V1`–`V28`):** Because original bank fields (merchant category, cardholder history, location) were PCA-transformed for privacy, SHAP can show *which* components drove a score (e.g., `V14`, `V4`, `V10`) but cannot translate them into human-readable merchant/user explanations.
- **Simulated drift is NOT real drift:** The concept + covariate shift in `src/drift.py` (`V14`/`V4` shift + `Amount * 1.5`) is artificially injected and strictly labelled `[SIMULATED]`. Real-world fraud shifts are often subtler and non-uniform.
- **Label delay:** Our streaming demo assumes confirmed fraud labels arrive immediately for rolling recall and retraining. In real banking, chargebacks take **days to weeks** to confirm, which delays error-based monitors.
- **No API authentication:** `app/api.py` is a local demo service without API keys, OAuth, rate limiting, or TLS—these must be added behind an API gateway before production deployment.
- **Isolation Forest added little:** Unsupervised `IsolationForest` scored `0.0418` Test PR-AUC; combining it as an OR-rule with XGBoost flooded alerts with legitimate outliers (60 to 2,073 extra false alarms for 0–5 extra frauds caught).

---

## What I Would Do Next
1. **Rich domain features (un-anonymized data):** Engineer rolling customer velocity (`tx_count_1h`, `amount_vs_user_30d_mean`), device/IP novelty, and merchant risk aggregates using strict point-in-time joins to prevent leakage.
2. **Cost-sensitive threshold optimization:** Replace the fixed `Precision >= 0.80` rule with explicit monetary expected-loss optimization (`FP_cost` vs `FN_amount`).
3. **Production hardening:** Add API key/JWT auth, Prometheus latency/prediction-drift metrics, and a delayed-label feedback queue (e.g., Kafka + Postgres) to feed verified chargebacks safely into scheduled retraining.
