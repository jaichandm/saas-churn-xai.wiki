# 🛡️ Enterprise SaaS Churn Intelligence & Explainable AI (XAI) — Technical Wiki

Welcome to the architectural documentation hub for **`saas-churn-xai`**, an end-to-end Machine Learning and Explainable AI system engineered to detect subscription churn, calibrate decision thresholds against asymmetric SaaS unit economics, and deliver sub-30ms account diagnostics via FastAPI and Streamlit.

---

## 🧭 Documentation Map

| Section | Focus Area | Key Artifacts & Modules |
| :--- | :--- | :--- |
| **[1. Problem Formulation & Economics](#1-problem-formulation--unit-economics)** | Asymmetric loss matrix & PR-AUC rationale | `models/threshold_config.json`, Notebook 01 & 03 |
| **[2. Data & Leakage-Free Pipeline](#2-data-architecture--leakage-prevention)** | Stratified splitting & domain features | `src/pipeline.py`, `models/preprocessor.joblib`, Notebook 02 |
| **[3. Model Selection & Cost Calibration](#3-model-selection--cost-calibration)** | Optuna 5-fold CV & `0.095` cutoff derivation | `models/lgbm_churn_model.txt`, Notebook 03 |
| **[4. Explainable AI (TreeSHAP) Engine](#4-explainable-ai-treeshap-engine)** | C++ `pred_contrib=True` & playbook mapping | `src/inference.py`, Notebook 04 |
| **[5. Production Serving & Zero-Pandas Runtime](#5-production-serving--zero-pandas-runtime)** | FastAPI, Pydantic v2, Streamlit & Docker | `app/api.py`, `app/dashboard.py`, `src/schema.py`, `Dockerfile` |

---

## 1. Problem Formulation & Unit Economics

Standard churn classifiers fail in production because they optimize for symmetric accuracy at a default `0.50` probability cutoff—ignoring the real financial asymmetry of subscription businesses:

* **Baseline Churn Rate:** ~26.5% across 7,043 customer accounts (`blastchar/telco-customer-churn`).
* **False Negative Cost ($C_{FN} = \$500.00$):** Unflagged churner leaves, forfeiting Annual Contract Value / Customer Lifetime Value (LTV).
* **False Positive Cost ($C_{FP} = \$50.00$):** Happy customer receives a proactive retention discount or Customer Success outreach call.

### Financial Objective Function
Rather than maximizing raw accuracy, the decision threshold $p^*$ is selected by sweeping $p \in [0.01, 0.99]$ on out-of-sample predictions to minimize total expected business loss:

$$\mathcal{L}(p) = \left(FN(p) \times \$500\right) + \left(FP(p) \times \$50\right)$$

---

## 2. Data Architecture & Leakage Prevention

To guarantee zero data leakage between training and evaluation—and zero train-serve skew in production—the pipeline enforces two strict boundaries:

1. **Split-First Isolation:** A stratified 80/20 train-test split (`stratify=y`) is executed on raw data *before* fitting any scalers, encoders, or statistical imputations.
2. **Deterministic Domain Feature Engineering (`src/pipeline.py`):** Both training and live API inference execute identical transformations:
   * **`ChargeRatio`**: $\frac{\text{TotalCharges}}{\text{tenure} \times \text{MonthlyCharges} + 10^{-5}}$ — Measures cumulative billing consistency while protecting `tenure == 0` accounts from `ZeroDivisionError`.
   * **`ServiceBreadth`**: Integer count (`0–6`) of active sticky add-on services (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
   * **`HighRiskCombo`**: Binary interaction flag isolating the highest-attrition segment (`Month-to-month` + `Fiber optic` + `TechSupport == No`).
   * **`ContractRiskScore`**: Ordinal commitment vulnerability (`Month-to-month: 2`, `One year: 1`, `Two year: 0`).

---

## 3. Model Selection & Cost Calibration

* **Primary Optimization Metric:** **PR-AUC** (`average_precision`) — Chosen over ROC-AUC because PR-AUC ignores True Negatives and directly evaluates minority-class precision-recall trade-offs.
* **Algorithm & Tuning:** Leaf-wise **LightGBM** (`scale_pos_weight` enabled) tuned via **Optuna** Bayesian TPE search across 5-fold stratified cross-validation.
* **Calibrated Operating Cutoff (`0.095`):** Because `scale_pos_weight` shifts raw probabilities upward and $C_{FN} : C_{FP} = 10 : 1$, empirical loss minimization sets the operational outreach threshold at **`0.095`**.

---

## 4. Explainable AI (TreeSHAP) Engine

Instead of returning an opaque risk score, `ChurnPredictorService` (`src/inference.py`) decomposes every prediction into game-theoretic Shapley values:

```text
[Validated CustomerInput]
        │
        ▼
[prepare_inference_features()] ──▶ [_MinimalFrame] ──▶ [ColumnTransformer]
                                                               │
                        ┌──────────────────────────────────────┘
                        ▼
        [LightGBM Booster.predict()] ──▶ Churn Probability (e.g., 0.5295)
                        │
                        ▼
[Booster.predict(pred_contrib=True)] ──▶ Exact C++ TreeSHAP Log-Odds
                        │
                        ▼
        [Top 3 Positive Risk Drivers] ──▶ [INTERVENTION_PLAYBOOK]