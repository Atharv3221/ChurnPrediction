# Customer Churn Prediction – Results & Progress

Telco customer churn prediction with **cost-sensitive decision thresholds** and (upcoming) **SHAP explanations**.
Every human-readable output of the project lives in this folder. Model binaries and prediction files stay in
`../artifacts/` because the scripts read them as inputs.

_Last updated: 2026-12-03 (stage 5)_

## Progress

| Stage | Status | Output |
|---|---|---|
| 1. Missing values + EDA | Done | [eda_report.txt](eda_report.txt), `plots/` |
| 2. Feature extraction + scaling | Done | [features_report.txt](features_report.txt) |
| 3. Imbalance-aware models (LogReg, MLP, XGBoost) | Done | [logistic_regression.md](logistic_regression.md), [mlp.md](mlp.md), [xgboost.md](xgboost.md) |
| 4. Cost-sensitive threshold selection | Done (placeholder costs) | [cost_comparison.md](cost_comparison.md), `cost_<model>.md` |
| 4b. Probability calibration experiment | Done (placeholder costs) | [calibration_report.md](calibration_report.md), `plots/calibration_<model>.png` |
| 5. Per-customer costs from CLTV | Done (c_offer, accept_rate are assumptions) | [cltv_cost_report.md](cltv_cost_report.md), `plots/cltv_cost_vs_contacted.png`, `plots/threshold_stability.png` |
| 5b. Cost regimes and fixed-budget targeting | Done (c_offer, accept_rate are assumptions) | [budget_targeting_report.md](budget_targeting_report.md), `plots/cost_regime_heatmap_<model>.png`, `plots/budget_targeting_<model>.png` |
| 6. SHAP explanations (LR, XGBoost) | Done | [shap_report.md](shap_report.md), `plots/shap/` |

## 1. Data and missing values

- **Dataset:** 7,043 customers, 21 columns. The target `Churn` is 26.5% Yes, so the classes are imbalanced. No duplicate rows or customer IDs.
- **Missing values:** only 11 blank `TotalCharges`. All of them have `tenure = 0`, meaning these customers have not been billed yet, so the values are set to **0** rather than imputed.
- **Strongest churn signals:**

  | Signal | Churn rate |
  |---|---:|
  | Month-to-month contract | 42.7% |
  | Electronic check payment | 45.3% |
  | Fiber optic internet | 41.9% |
  | No online security / tech support | ~42% |
  | Senior citizens | 41.7% |

  Low tenure is also a strong signal: churners average 18 months, against 38 for customers who stay.

![Churn rate by category](plots/churn_rate_by_category.png)

## 2. Features

- **34 features:** 7 continuous and 27 binary.
- **Engineered features:**
  - AvgMonthlyCharge, ChargeIncrease
  - NumAddonServices, NumServices
  - IsAutoPayment, IsNewCustomer (tenure ≤ 6)
  - LivesAlone, FiberNoSupport
  - LogTotalCharges (replaces the skewed TotalCharges)
- **Cleanup:**
  - "No internet/phone service" is collapsed to "No".
  - Exact-duplicate flags were removed, because duplicates would split SHAP credit.
- **Split:** stratified **70/15/15** train/validation/test (4,929 / 1,057 / 1,057), `random_state=42`.
  - Scalers are fit on train only.
  - Validation is used for every tuning and threshold choice. Test is used only for final evaluation.
- **Three feature versions:**
  - `raw`: unscaled, used by XGBoost.
  - `std`: StandardScaler on the continuous features, used by LogReg and MLP.
  - `norm`: MinMax on all features.

## 3. Models (test set, 280 churners of 1,057)

All three handle the class imbalance through weighting. Without weighting, the baselines reached only about 0.52 recall.

| Model | Imbalance handling | ROC-AUC | PR-AUC | Recall @0.50 | Missed churners @0.50 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `class_weight="balanced"` | **0.857** | **0.679** | 0.811 | 53 |
| MLP (32→16) | balanced sample weights | 0.854 | 0.656 | 0.818 | 51 |
| XGBoost (depth 3, 113 trees) | `scale_pos_weight=2.77` | 0.855 | 0.667 | **0.829** | **48** |

Accuracy is about 0.75 and is deliberately not optimized. A model that always predicts "no churn" scores 73.5% while catching no churners.

## 4. Cost-sensitive thresholds

**Cost** = missed churners × **C_FN** + unneeded offers × **C_FP**.

The costs are currently **placeholders**:
- C_FN = 500: about 8 months × the average 65 monthly bill.
- C_FP = 100: one retention offer.

Each model's threshold minimizes validation cost and is then evaluated once on test.

| Model | Threshold | Val cost | Test cost | Missed churners | False alarms | Recall |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** (selected) | 0.45 | **46,600** | 44,600 | 40 | 246 | 0.857 |
| MLP | 0.48 | 46,800 | **42,000** | 40 | 220 | 0.857 |
| XGBoost | 0.44 | 48,700 | 45,000 | 39 | 255 | 0.861 |
| _Contact nobody_ | – | – | 140,000 | 280 | 0 | 0 |
| _Contact everyone_ | – | – | 77,700 | 0 | 777 | 1.0 |

- **Logistic Regression is selected** because it has the lowest validation cost. Its test cost is **68% below doing nothing**.
- **The models are statistically tied.** In a paired bootstrap, every 95% CI for the cost difference between models includes 0.
- **The cost-optimal thresholds sit at about 0.45**, not at the textbook C_FP/(C_FP+C_FN) = 0.17. Class weighting inflates the predicted probabilities, which shifts the best threshold upward.
- **The cost curves are flat between about 0.2 and 0.5**, so the exact threshold matters little. The threshold moves sharply only once a missed churner costs **10× or more** than an offer.

![Logistic Regression cost curve](plots/cost_curve_logistic_regression.png)

## 4b. Probability calibration

The question was whether calibrating the probabilities makes the textbook threshold C_FP/(C_FP+C_FN) as good as
the threshold swept on validation.

- **The calibrators never see validation or test data.** 5-fold out-of-fold predictions on the training set
  (same hyperparameters) are used to fit Platt and isotonic calibrators. These are then applied to the saved
  validation and test probabilities.
- **Raw probabilities are badly miscalibrated.** Test ECE is about 0.14-0.15 and the mean predicted churn is 0.41,
  against an actual rate of 0.265. After calibration, ECE drops to 0.01-0.03 and Brier from about 0.16 to 0.13.
  ROC-AUC is unchanged.
- **After calibration the textbook threshold works.** At C_FN=500, C_FP=100 the swept thresholds drop from about
  0.45 to 0.12-0.24, close to the textbook 0.167. The test-cost gap is within bootstrap noise for every model and
  calibrator. Across the six cost ratios it is within noise in 17/18 cases for each calibrator, against 5/18 without
  calibration.
- **Saved files:** calibrated probabilities are in `../artifacts/<model>_probs_calibrated.csv`, using the method
  with the lower validation Brier score. The model selection above is unchanged; it still uses the uncalibrated
  probabilities.

## 5. Per-customer costs from CLTV (stage 5)

The flat C_FN/C_FP costs above are kept as the **baseline**. Stage 5 adds a per-customer cost model built on IBM's
CLTV score, joined by customer ID from the 33-column release. All 7,043 customers matched and there were
0 label mismatches. Only CLTV is used, and only as a cost input; the 34 model features are
unchanged and no model was retrained.

| Outcome for customer i | Cost |
|---|---|
| Missed churner | CLTV_i |
| Contacted churner | c_offer + (1 - accept_rate) x CLTV_i |
| Contacted non-churner | c_offer |

**c_offer = 100 and accept_rate = 0.3 are assumptions** (flags `--c-offer`, `--accept-rate`). CLTV ranges from
2,003 to 6,500 (median 4,527); churners'
median is 4,238 and non-churners' is 4,620.

Test cost under each rule. The last column is (a) - (b, calibrated) from a 5,000-resample paired bootstrap.

| Model | (a) global threshold swept on val | (b) per-customer Bayes, calibrated | (b) Bayes, uncalibrated | (a) - (b cal) [95% CI] |
|---|---:|---:|---:|---:|
| Logistic Regression | 874,695 (t = 0.09) | 873,231 | 878,937 | +1,464 [-5,164, +7,143] |
| MLP | 873,995 (t = 0.09) | 871,831 | 878,813 | +2,164 [-4,606, +7,969] |
| XGBoost | 874,075 (t = 0.13) | 871,367 | 881,230 | +2,708 [-929, +7,252] |

For reference: contacting nobody costs 1,132,136 and contacting everyone 898,195.

- **The per-customer Bayes rule** (contact if p > c_offer / (accept_rate x CLTV)) on calibrated probabilities is
  the cheapest rule for every model, but **not significantly** cheaper than a global threshold.
- **Calibration matters**: the same rule on uncalibrated probabilities costs more for every model, significantly so
  for MLP and XGBoost.
- **Almost everyone is worth contacting** under these assumptions, because CLTV is about 40x the offer cost. The
  personal thresholds are 0.05-0.17. This conclusion depends on the assumed accept_rate and c_offer; the report
  has a 4 x 3 sensitivity grid.
- **EMPC** (Verbraken, Verbeke & Baesens 2013) barely separates the models: the best-to-worst gap is 1.3% or less.
- **Threshold stability:** re-sweeping on 1,000 bootstrap resamples of validation moves the uncalibrated threshold
  by a standard deviation of 0.07-0.12. The calibrated textbook threshold has no spread.

## 5b. Cost regimes and fixed-budget targeting

The offer cost is set as a fraction of the mean training-set CLTV (4,404.85) with `--offer-frac`:
offer_frac 0.05, 0.10, 0.20 and 0.30 give c_offer = 220, 440, 881, 1,321.

- **Cost regimes** (offer_frac x accept_rate, 16 settings per model): the per-customer Bayes rule is significantly
  cheaper than one global threshold in 9 of 48 cells and never significantly more expensive. The significant cells
  all have break-even probability offer_frac / accept_rate of about 0.33-0.67, i.e. when only part of the customer
  base is worth an offer.
- **Fixed budget** (K = 5-30% of test customers): ranking by expected profit p x accept_rate x CLTV - c_offer
  earns more than ranking by churn probability in every (model, K) case, significantly at K = 10% and 15% for every
  model. It reaches fewer churners but more valuable ones. With equal budgets the offer cost cancels from this
  difference; it only decides whether the campaign pays at all.

## 6. SHAP explanations

SHAP values were computed on the test set for Logistic Regression (LinearExplainer, training-set background) and
XGBoost (TreeExplainer, the 113 trees the model actually uses). They explain the raw log-odds; calibration is
monotone, so feature rankings are unchanged.

- **Top features.** LR: LogTotalCharges, InternetService_Fiber_optic, Contract_Month_to_month, Contract_Two_year, InternetService_No. XGBoost:
  Contract_Month_to_month, tenure, FiberNoSupport, Contract_Two_year, InternetService_Fiber_optic. The rank correlation between the two models is
  0.37; for LR, SHAP and coefficient ranks agree (0.94).
- **Stated churn reasons.** Agreement is 11.4% (LR) and
  13.5% (XGBoost), against 12.8% and
  14.1% with shuffled reasons (p = 0.96 and
  0.72), so it is no better than chance. This is a weak check: the category mapping is hand-made,
  reasons are self-reported, and no feature measures competitor offers.
- **Budget link** (offer_frac 0.10, K = 10%). Customers picked only by the profit ranking have about twice the CLTV
  of those picked only by the risk ranking (LR 5,357 vs
  2,686) and a lower churn probability. All are on month-to-month contracts.

## Files in this folder

| File | Contents |
|---|---|
| `eda_report.txt` | Missing-value handling, summary statistics, churn rate by every category, correlations |
| `features_report.txt` | Feature list, split sizes, scaling checks |
| `logistic_regression.md`, `mlp.md`, `xgboost.md` | Per-model training and evaluation at 0.50 and at the F2-optimized threshold |
| `cost_logistic_regression.md`, `cost_mlp.md`, `cost_xgboost.md` | Per-model cost analysis and cost-ratio sensitivity |
| `cost_comparison.md` | Cross-model comparison, model selection and bootstrap significance |
| `calibration_report.md` | Platt/isotonic calibration, reliability, textbook-vs-swept threshold at every cost ratio |
| `cltv_cost_report.md` | Stage 5: CLTV join and stats, decision rules, bootstrap, sensitivity, EMPC, threshold stability |
| `budget_targeting_report.md` | Cost regimes (offer_frac x accept_rate) and fixed-budget targeting, with bootstrap CIs |
| `shap_report.md` | Stage 6: SHAP global/local explanations, rank comparison, churn-reason agreement, budget link |
| `plots/` | EDA charts, validation cost curves, reliability diagrams, CLTV cost-vs-contacted, threshold stability, cost-regime heatmaps, budget targeting; `plots/shap/` for SHAP |

## How to reproduce

```bash
./run_pipeline.sh                          # full pipeline, flat and CLTV cost modes, default assumptions
./run_pipeline.sh --c-fn 800 --c-fp 50     # other flat costs
./run_pipeline.sh --c-offer 50 --accept-rate 0.5   # other CLTV-mode assumptions
./run_pipeline.sh --offer-frac 0.1                 # c_offer as a share of mean training-set CLTV
```

The pipeline uses the project virtual environment in `venv/`, with dependencies pinned in `requirements.txt`.

## Next steps

1. Replace the c_offer and accept_rate assumptions with measured campaign figures and rerun
   (`./run_pipeline.sh --c-offer X --accept-rate Y`). With calibrated probabilities, the per-customer Bayes rule
   needs no re-sweep.
2. Counterfactual / recourse recommendations: which changes (e.g. contract type, support add-ons) would lower a
   customer's churn risk, and at what cost.
3. A time-aware or cross-validated evaluation; every result here comes from one split with about 280 test churners.
