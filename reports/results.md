# FraudX Verified Results

Generated automatically by `src/make_results.py` from saved artifacts, `data/creditcard.csv`, and `reports/drift_decisions.log`.

## 1. Dataset & Chronological Splits
- **Dataset (`data/creditcard.csv`, 150.8 MB):** 284,807 rows x 31 columns
- **Legit (`Class = 0`):** 284,315 | **Fraud (`Class = 1`):** 492 (**0.1727%**)
- **Missing values:** 0
- **Train (first 64%):** 182,276 rows | 365 frauds
- **Validation (next 16%):** 45,569 rows | 52 frauds
- **Test (last 20%, chronological):** 56,962 rows | **75 frauds** (0.1317%)

## 2. Test Baselines vs Final Saved Model
- **Saved Artifact:** `XGBoost (with_hour_of_day)` (`541.9 KB`), Validation-tuned threshold = `0.2682` (`Max Recall` subject to `Precision >= 0.80`)

| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (Always Legit) | - | 0.9987 | 0.0000 | 0.0000 | 0.0000 | 0.0013 |
| Logistic Regression (balanced) | 0.5000 | 0.9845 | 0.0711 | 0.8933 | 0.1318 | 0.7622 |
| **XGBoost (with_hour_of_day) (Final)** | **0.2682** | **0.9995** | **0.8636** | **0.7600** | **0.8085** | **0.7996** |

- **Final Test Confusion Matrix:** `TN = 56,878`, `FP = 9`, `FN = 18`, `TP = 57`
- **75-Fraud Caveat:** The 20% chronological test set contains only **75 frauds**, so each single fraud changes Recall by `1.33%`.
- **Threshold Retraining Caveat:** Threshold was tuned on validation for a model trained on train only, then applied to the model retrained on train+validation.

## 3. Validation Model Comparison (Default 0.5000 Threshold)
| Model | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| LogisticRegression + SMOTE | 0.0443 | 0.8654 | 0.0843 | 0.7749 |
| LogisticRegression (balanced) | 0.0411 | 0.8846 | 0.0786 | 0.7737 |
| XGBoost (scale_pos_weight) | 0.9024 | 0.7115 | 0.7957 | 0.7628 |
| RandomForest (balanced_subsample) | 0.9688 | 0.5962 | 0.7381 | 0.7244 |

## 4. Time Feature Ablation & 4-Fold `TimeSeriesSplit` CV (XGBoost)
- **4-Fold CV validation fraud counts:** 52 to 102 frauds per fold
| Time Mode | Val PR-AUC | CV Mean PR-AUC | CV Std PR-AUC |
| --- | ---: | ---: | ---: |
| `with_hour_of_day` | 0.7674 | 0.7721 | 0.0533 |
| `with_time` | 0.7628 | 0.7713 | 0.0539 |
| `without_time` | 0.7682 | 0.7670 | 0.0454 |

## 5. Unsupervised Isolation Forest (No Labels, No Time)
- **Validation PR-AUC:** `0.0288` | **Test PR-AUC:** `0.0418`

## 6. Natural Drift Check (Windows 7 & 8)
- **Window 7 (partly in-sample, ~40% in train):** `56` frauds, PR-AUC = `0.9227`, `V4` KS = `0.1224`
- **Window 8 (fully out-of-sample):** `38` frauds, PR-AUC = `0.7335`, `V4` KS = `0.1390`

## 7. `[SIMULATED]` Drift & Controlled Retraining (`reports/drift_decisions.log`)
```text
[2026-12-12T21:32:22] [SIMULATED] RETRAINED candidate XGBoost on 251905 rows (orig train+val=227845 + pre-cutoff stream=24060, total frauds=464).
[2026-12-12T21:32:22] [SIMULATED] COMPARED on 32902 held-out post-drift rows (28 frauds): Old PR-AUC=0.1830 (Rec=0.0714 @ P=0.2500) vs New PR-AUC=0.6746 (Rec=0.7143 @ P>=0.2500); Diff=+0.4916, 95% CI=[+0.3350, +0.6111].
[2026-12-12T21:32:22] [SIMULATED] DEPLOYED: Bootstrap 95% CI lower bound (+0.3350) > 0 AND held-out slice has 28 >= 20 frauds.
```
