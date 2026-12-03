# Customer Churn Prediction – All Results

_Generated 2026-12-03 by `build_all_results.py` from the reports in `results/`. Do not edit by hand; rerun the script instead._

## Contents

- [1. Project Overview & Progress](#1-project-overview--progress)
- [2. Exploratory Data Analysis](#2-exploratory-data-analysis)
- [3. Feature Extraction & Scaling](#3-feature-extraction--scaling)
- [4. Model Results](#4-model-results)
- [5. Cost-Sensitive Analysis](#5-cost-sensitive-analysis)
- [6. Probability Calibration](#6-probability-calibration)
- [7. Stage 5: Per-Customer (CLTV) Costs](#7-stage-5-per-customer-cltv-costs)
- [8. Cost Regimes and Fixed-Budget Targeting](#8-cost-regimes-and-fixed-budget-targeting)
- [9. Stage 6: SHAP Explanations](#9-stage-6-shap-explanations)
- [10. Reproducing the Results](#10-reproducing-the-results)

## 1. Project Overview & Progress

### Customer Churn Prediction – Results & Progress

Telco customer churn prediction with **cost-sensitive decision thresholds** and (upcoming) **SHAP explanations**.
Every human-readable output of the project lives in this folder. Model binaries and prediction files stay in
`../artifacts/` because the scripts read them as inputs.

_Last updated: 2026-12-03 (stage 5)_

#### Progress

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

#### 1. Data and missing values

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

#### 2. Features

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

#### 3. Models (test set, 280 churners of 1,057)

All three handle the class imbalance through weighting. Without weighting, the baselines reached only about 0.52 recall.

| Model | Imbalance handling | ROC-AUC | PR-AUC | Recall @0.50 | Missed churners @0.50 |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `class_weight="balanced"` | **0.857** | **0.679** | 0.811 | 53 |
| MLP (32→16) | balanced sample weights | 0.854 | 0.656 | 0.818 | 51 |
| XGBoost (depth 3, 113 trees) | `scale_pos_weight=2.77` | 0.855 | 0.667 | **0.829** | **48** |

Accuracy is about 0.75 and is deliberately not optimized. A model that always predicts "no churn" scores 73.5% while catching no churners.

#### 4. Cost-sensitive thresholds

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

#### 4b. Probability calibration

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

#### 5. Per-customer costs from CLTV (stage 5)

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

#### 5b. Cost regimes and fixed-budget targeting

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

#### 6. SHAP explanations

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

#### Files in this folder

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

#### How to reproduce

```bash
./run_pipeline.sh                          # full pipeline, flat and CLTV cost modes, default assumptions
./run_pipeline.sh --c-fn 800 --c-fp 50     # other flat costs
./run_pipeline.sh --c-offer 50 --accept-rate 0.5   # other CLTV-mode assumptions
./run_pipeline.sh --offer-frac 0.1                 # c_offer as a share of mean training-set CLTV
```

The pipeline uses the project virtual environment in `venv/`, with dependencies pinned in `requirements.txt`.

#### Next steps

1. Replace the c_offer and accept_rate assumptions with measured campaign figures and rerun
   (`./run_pipeline.sh --c-offer X --accept-rate Y`). With calibrated probabilities, the per-customer Bayes rule
   needs no re-sweep.
2. Counterfactual / recourse recommendations: which changes (e.g. contract type, support add-ons) would lower a
   customer's churn risk, and at what cost.
3. A time-aware or cross-validated evaluation; every result here comes from one split with about 280 test churners.

## 2. Exploratory Data Analysis

### Plots

**Churn distribution (26.5% churn, imbalanced)**

![Churn distribution (26.5% churn, imbalanced)](plots/churn_distribution.png)

**Tenure, MonthlyCharges and TotalCharges distributions by churn**

![Tenure, MonthlyCharges and TotalCharges distributions by churn](plots/numeric_distributions.png)

**Numeric features vs churn**

![Numeric features vs churn](plots/numeric_boxplots.png)

**Churn rate for every categorical feature**

![Churn rate for every categorical feature](plots/churn_rate_by_category.png)

**Correlation between numeric features and churn**

![Correlation between numeric features and churn](plots/correlation_heatmap.png)

### Full EDA report (missing values, summary statistics, churn rate by category, correlations)

```text

======================================================================
RAW DATA
======================================================================
Shape: (7043, 21)
Duplicate rows: 0
Duplicate customerIDs: 0

======================================================================
MISSING VALUES (before)
======================================================================
TotalCharges    11

Rows with missing TotalCharges:
      customerID  tenure  MonthlyCharges  TotalCharges
488   4472-LVYGI       0           52.55           NaN
753   3115-CZMZD       0           20.25           NaN
936   5709-LVOEQ       0           80.85           NaN
1082  4367-NUYAO       0           25.75           NaN
1340  1371-DWPAZ       0           56.05           NaN
3331  7644-OMVMY       0           19.85           NaN
3826  3213-VVOLG       0           25.35           NaN
4380  2520-SGTTA       0           20.00           NaN
5218  2923-ARZLG       0           19.70           NaN
6670  4075-WKNIU       0           73.35           NaN
6754  2775-SEFEE       0           61.90           NaN

======================================================================
MISSING VALUES (after)
======================================================================
Total missing cells: 0

======================================================================
DTYPES
======================================================================
customerID              str
gender                  str
SeniorCitizen           str
Partner                 str
Dependents              str
tenure                int64
PhoneService            str
MultipleLines           str
InternetService         str
OnlineSecurity          str
OnlineBackup            str
DeviceProtection        str
TechSupport             str
StreamingTV             str
StreamingMovies         str
Contract                str
PaperlessBilling        str
PaymentMethod           str
MonthlyCharges      float64
TotalCharges        float64
Churn                   str

======================================================================
NUMERIC SUMMARY
======================================================================
        tenure  MonthlyCharges  TotalCharges
count  7043.00         7043.00       7043.00
mean     32.37           64.76       2279.73
std      24.56           30.09       2266.79
min       0.00           18.25          0.00
25%       9.00           35.50        398.55
50%      29.00           70.35       1394.55
75%      55.00           89.85       3786.60
max      72.00          118.75       8684.80

======================================================================
CHURN DISTRIBUTION
======================================================================
       count    pct
Churn              
No      5174  73.46
Yes     1869  26.54

======================================================================
CHURN RATE BY CATEGORY (%)
======================================================================

gender:
gender
Female    26.9
Male      26.2

SeniorCitizen:
SeniorCitizen
Yes    41.7
No     23.6

Partner:
Partner
No     33.0
Yes    19.7

Dependents:
Dependents
No     31.3
Yes    15.5

PhoneService:
PhoneService
Yes    26.7
No     24.9

MultipleLines:
MultipleLines
Yes                 28.6
No                  25.0
No phone service    24.9

InternetService:
InternetService
Fiber optic    41.9
DSL            19.0
No              7.4

OnlineSecurity:
OnlineSecurity
No                     41.8
Yes                    14.6
No internet service     7.4

OnlineBackup:
OnlineBackup
No                     39.9
Yes                    21.5
No internet service     7.4

DeviceProtection:
DeviceProtection
No                     39.1
Yes                    22.5
No internet service     7.4

TechSupport:
TechSupport
No                     41.6
Yes                    15.2
No internet service     7.4

StreamingTV:
StreamingTV
No                     33.5
Yes                    30.1
No internet service     7.4

StreamingMovies:
StreamingMovies
No                     33.7
Yes                    29.9
No internet service     7.4

Contract:
Contract
Month-to-month    42.7
One year          11.3
Two year           2.8

PaperlessBilling:
PaperlessBilling
Yes    33.6
No     16.3

PaymentMethod:
PaymentMethod
Electronic check             45.3
Mailed check                 19.1
Bank transfer (automatic)    16.7
Credit card (automatic)      15.2

======================================================================
NUMERIC MEANS BY CHURN
======================================================================
       tenure  MonthlyCharges  TotalCharges
Churn                                      
No      37.57           61.27       2549.91
Yes     17.98           74.44       1531.80

======================================================================
CORRELATION (numeric + churn flag)
======================================================================
                tenure  MonthlyCharges  TotalCharges  Churn
tenure           1.000           0.248         0.826 -0.352
MonthlyCharges   0.248           1.000         0.651  0.193
TotalCharges     0.826           0.651         1.000 -0.198
Churn           -0.352           0.193        -0.198  1.000

Plots saved to /home/atharv/Desktop/projects/majorProjectChurn/results/plots/
Cleaned data saved to /home/atharv/Desktop/projects/majorProjectChurn/data/interim/data_clean.csv
```

## 3. Feature Extraction & Scaling

```text

======================================================================
FEATURES
======================================================================
34 features, 7 continuous, 27 binary
gender                                     int64
SeniorCitizen                              int64
Partner                                    int64
Dependents                                 int64
tenure                                     int64
PhoneService                               int64
MultipleLines                              int64
OnlineSecurity                             int64
OnlineBackup                               int64
DeviceProtection                           int64
TechSupport                                int64
StreamingTV                                int64
StreamingMovies                            int64
PaperlessBilling                           int64
MonthlyCharges                           float64
AvgMonthlyCharge                         float64
ChargeIncrease                           float64
NumAddonServices                           int64
NumServices                                int64
IsAutoPayment                              int64
IsNewCustomer                              int64
LivesAlone                                 int64
FiberNoSupport                             int64
LogTotalCharges                          float64
InternetService_DSL                        int64
InternetService_Fiber_optic                int64
InternetService_No                         int64
Contract_Month_to_month                    int64
Contract_One_year                          int64
Contract_Two_year                          int64
PaymentMethod_Bank_transfer_automatic      int64
PaymentMethod_Credit_card_automatic        int64
PaymentMethod_Electronic_check             int64
PaymentMethod_Mailed_check                 int64

======================================================================
SPLIT
======================================================================
Train: (4929, 34), churn rate 0.265
Val:   (1057, 34), churn rate 0.266
Test:  (1057, 34), churn rate 0.265

======================================================================
STANDARDIZED (train, continuous) - expect mean 0, std 1
======================================================================
                  mean  std
tenure            -0.0  1.0
MonthlyCharges    -0.0  1.0
LogTotalCharges    0.0  1.0
AvgMonthlyCharge   0.0  1.0
ChargeIncrease     0.0  1.0
NumAddonServices  -0.0  1.0
NumServices       -0.0  1.0

======================================================================
NORMALIZED (train) - expect range [0, 1]
======================================================================
                  min  max
tenure            0.0  1.0
MonthlyCharges    0.0  1.0
LogTotalCharges   0.0  1.0
AvgMonthlyCharge  0.0  1.0
ChargeIncrease    0.0  1.0
NumAddonServices  0.0  1.0
NumServices       0.0  1.0

Saved datasets to /home/atharv/Desktop/projects/majorProjectChurn/data/processed/ and scalers to /home/atharv/Desktop/projects/majorProjectChurn/artifacts/scalers.joblib
```

## 4. Model Results

### Logistic Regression – Cost-Sensitive Churn Prediction

All numbers below come from running `train_logistic_regression.py` (`venv/bin/python train_logistic_regression.py`).

#### Dataset

- Source: IBM Telco Customer Churn (`data/data.csv`), 7043 customers, 21 raw columns.
- Target: `Churn` (Yes/No), encoded as 1 = churn, 0 = no churn.
- Model input: `data/processed/X_{train,val,test}_std.csv` and `y_{train,val,test}.csv`, produced by `eda.py` and `features.py`; 34 features.
- Stratified 70/15/15 train/validation/test split, `random_state=42`: train 4929, validation 1057, test 1057 rows.
- The validation set is used for choosing the regularization strength and the decision threshold. The test set is used once, for final evaluation.

#### Class Distribution

| Split | Rows | No Churn (0) | Churn (1) |
|---|---:|---:|---:|
| Train | 4929 | 3621 (73.5%) | 1308 (26.5%) |
| Validation | 1057 | 776 (73.4%) | 281 (26.6%) |
| Test | 1057 | 777 (73.5%) | 280 (26.5%) |
| Total | 7043 | 5174 (73.5%) | 1869 (26.5%) |

#### Preprocessing

- **Missing values** (`eda.py`): the only missing values are 11 blank `TotalCharges` entries, all with `tenure = 0` (customers not yet billed), filled with 0.
- **Duplicates**: none in the data, so nothing was removed. `customerID` is dropped as an identifier.
- **Feature engineering** (`features.py`): "No internet service" / "No phone service" collapsed to "No"; engineered `AvgMonthlyCharge`, `ChargeIncrease`, `NumAddonServices`, `NumServices`, `IsAutoPayment`, `IsNewCustomer` (tenure <= 6), `LivesAlone`, `FiberNoSupport`, and `LogTotalCharges` (replaces `TotalCharges`).
- **Encoding**: binary Yes/No columns and gender mapped to 0/1; `InternetService`, `Contract` and `PaymentMethod` one-hot encoded. 34 features in total (7 continuous, 27 binary).
- **Scaling**: `StandardScaler` on the 7 continuous features (`tenure`, `MonthlyCharges`, `LogTotalCharges`, `AvgMonthlyCharge`, `ChargeIncrease`, `NumAddonServices`, `NumServices`), **fit on the training set only** and applied to validation/test. Binary flags are left as 0/1.
- No preprocessing step, hyperparameter or threshold uses test-set information.

#### Class Imbalance Handling

- **Original class distribution (train)**: 3621 non-churn (73.5%) vs 1308 churn (26.5%), about 2.77 non-churners per churner.
- **`class_weight="balanced"`**: each class is weighted by `n_samples / (n_classes * n_class_samples)`. On the training set this gives:
  - No Churn (0): 4929 / (2 x 3621) = **0.6806**
  - Churn (1): 4929 / (2 x 1308) = **1.8842**
  - A churner therefore counts **2.77x** as much as a non-churner in the log-loss, so both classes contribute equally in total.
- **Why it is necessary**: with ~73.5% / 26.5% classes, an unweighted model minimizes loss mostly on the majority class and pushes churn probabilities down. The earlier unweighted baseline caught only about half of the churners (recall 0.521). A false negative (a churner we do not contact) costs far more than a false positive (an unneeded retention offer), so the loss should not be dominated by the majority class. Weighting shifts the probabilities upward for churn-like customers; the threshold search then trades precision for recall explicitly.

#### Model

- `sklearn.linear_model.LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000, random_state=42)`
- **Regularization**: L2 (the scikit-learn default). `C` was chosen from [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] by **validation PR-AUC** (threshold-independent; test not used):

| C | Val ROC-AUC | Val PR-AUC |
|---:|---:|---:|
| 0.001 | 0.8303 | 0.6297 |
| 0.01 | 0.8346 | 0.6362 |
| 0.1 | 0.8362 | 0.6415 |
| 1.0 (selected) | 0.8369 | 0.6447 |
| 10.0 | 0.8370 | 0.6441 |
| 100.0 | 0.8371 | 0.6447 |

- Train ROC-AUC 0.8546 vs test ROC-AUC 0.8573: little overfitting.
- Largest positive coefficients (raise churn odds): InternetService_Fiber_optic (+0.87), Contract_Month_to_month (+0.78), NumServices (+0.44), PaperlessBilling (+0.36), StreamingMovies (+0.22).
- Largest negative coefficients (lower churn odds): InternetService_No (-1.09), Contract_Two_year (-1.03), LogTotalCharges (-0.73), PhoneService (-0.43), TechSupport (-0.41).
- Saved to `artifacts/logistic_regression.joblib` (model, chosen threshold, C, feature names). Validation and test probabilities are in `artifacts/logistic_regression_probs.csv` (`split,y_true,proba`).

#### Baseline Evaluation

Threshold = 0.50, **test set**:

| Metric | Score |
|---|---:|
| Accuracy | 0.7455 |
| Precision | 0.5124 |
| Recall | 0.8107 |
| F1-score | 0.6279 |
| F2-score | 0.7262 |
| ROC-AUC | 0.8573 |
| PR-AUC | 0.6788 |
| False Positives | 216 |
| False Negatives | 53 |

Confusion matrix (test, threshold 0.50):

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| **Actual No Churn** | 561 (TN) | 216 (FP) |
| **Actual Churn** | 53 (FN) | 227 (TP) |

Validation set at threshold 0.50: accuracy 0.7512, precision 0.5216, recall 0.7722, F1 0.6227, F2 0.7045, ROC-AUC 0.8369, PR-AUC 0.6447, FP 199, FN 64.

#### Threshold Optimization

- Probabilities were computed on the **validation set only**. Thresholds from 0.10 to 0.90 in steps of 0.01 (81 values) were evaluated.
- **Criterion**: maximize **F2-score** (beta = 2, recall weighted 4x as much as precision in the harmonic mean). This is the same rule used for the MLP and XGBoost models, so the three are comparable. F2 favors recall but still penalizes a collapse in precision, unlike maximizing recall alone (which would go to the lowest threshold).
- **Selected threshold: 0.45** (validation F2 = 0.7359, vs 0.7045 at 0.50).
- The test set was not looked at during this selection.

Validation sweep (selected rows):

| Threshold | Precision | Recall | F1 | F2 | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.3886 | 0.9253 | 0.5474 | 0.7250 | 409 | 21 |
| 0.25 | 0.4123 | 0.9039 | 0.5663 | 0.7299 | 362 | 27 |
| 0.30 | 0.4269 | 0.8826 | 0.5754 | 0.7273 | 333 | 33 |
| 0.35 | 0.4449 | 0.8612 | 0.5867 | 0.7254 | 302 | 39 |
| 0.40 | 0.4742 | 0.8505 | 0.6089 | 0.7340 | 265 | 42 |
| 0.45 (selected) | 0.5076 | 0.8292 | 0.6297 | 0.7359 | 226 | 48 |
| 0.50 | 0.5216 | 0.7722 | 0.6227 | 0.7045 | 199 | 64 |
| 0.60 | 0.5736 | 0.6797 | 0.6221 | 0.6555 | 142 | 90 |

Validation set at threshold 0.45: accuracy 0.7408, precision 0.5076, recall 0.8292, F1 0.6297, F2 0.7359, ROC-AUC 0.8369, PR-AUC 0.6447, FP 226, FN 48.

#### Final Evaluation

Threshold = 0.45, **test set** (single final evaluation):

| Metric | Score |
|---|---:|
| Accuracy | 0.7294 |
| Precision | 0.4938 |
| Recall | 0.8571 |
| F1-score | 0.6266 |
| F2-score | 0.7472 |
| ROC-AUC | 0.8573 |
| PR-AUC | 0.6788 |
| False Positives | 246 |
| False Negatives | 40 |

Confusion matrix (test, threshold 0.45):

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| **Actual No Churn** | 531 (TN) | 246 (FP) |
| **Actual Churn** | 40 (FN) | 240 (TP) |

ROC-AUC and PR-AUC do not depend on the threshold, so they are the same as in the baseline.

#### False Negative Reduction

Test set (280 actual churners):

| | Threshold 0.50 | Optimized Threshold (0.45) |
|---|---:|---:|
| Recall | 0.8107 | 0.8571 |
| Precision | 0.5124 | 0.4938 |
| F1 | 0.6279 | 0.6266 |
| F2 | 0.7262 | 0.7472 |
| False Negatives | 53 | 40 |
| False Positives | 216 | 246 |

False negatives before threshold optimization:
53

False negatives after threshold optimization:
40

Reduction:
53 - 40 = **13** (24.5% fewer missed churners), at the cost of +30 false positives.

#### Observations

- **Churn detection**: class weighting alone already moves recall at 0.50 to 0.811 on test (the unweighted baseline in project memory had 0.521 on its earlier 80/20 split). With the F2 threshold, the model catches 240 of 280 test churners (recall 0.857).
- **False-negative reduction**: missed churners drop from 53 to 40 (13 fewer).
- **Precision/recall tradeoff**: precision moves from 0.512 to 0.494 and false positives from 216 to 246 (+30). Accuracy moves from 0.746 to 0.729; accuracy is not the target metric here. F1 goes from 0.628 to 0.627, while F2 goes from 0.726 to 0.747.
- **Ranking quality** is unchanged by the threshold: test ROC-AUC 0.857, PR-AUC 0.679 (churn base rate 0.265).
- **Is the optimized threshold useful?** Yes. When a missed churner costs much more than a retention offer, trading the extra false positives for fewer missed churners is worthwhile, and test F2 improves, which shows the validation-chosen threshold generalizes. The final operating point should come from the cost-sensitive stage (FN cost vs FP cost) using the saved validation probabilities.

### MLP – Cost-Sensitive Churn Prediction

All numbers below come from running `train_mlp.py` (scikit-learn 1.9.1).

#### Dataset

- IBM Telco Customer Churn: `data/data.csv`, with 7043 customers and 21 raw columns. The target is `Churn` (1 = churned).
- The model reads the prepared features in `data/processed/X_{train,val,test}_std.csv` and `y_{train,val,test}.csv`, which `eda.py` and `features.py` produce.
- There are 34 model features after feature engineering and encoding.

#### Class Distribution

| Split | Rows | Churn (1) | No churn (0) | Churn rate |
|---|---:|---:|---:|---:|
| Train | 4929 | 1308 | 3621 | 26.5% |
| Val | 1057 | 281 | 776 | 26.6% |
| Test | 1057 | 280 | 777 | 26.5% |
| **Total** | 7043 | 1869 | 5174 | 26.5% |

About 73.5% of customers stay and 26.5% churn. The split is stratified, so every split keeps the same ratio.

#### Preprocessing

- **Missing values:** `eda.py` filled the only 11 missing values, which are blank `TotalCharges` entries. All of them have `tenure = 0`, so they were set to 0 because these customers have not been billed yet.
- **Duplicates:** The data has no duplicate rows, so nothing was removed.
- **Feature engineering** (`features.py`): "No internet service" and "No phone service" are collapsed to "No". The new features are AvgMonthlyCharge, ChargeIncrease, NumAddonServices, NumServices, IsAutoPayment, IsNewCustomer (tenure <= 6), LivesAlone, FiberNoSupport and LogTotalCharges, which replaces TotalCharges. `customerID` is dropped.
- **Encoding:** Binary Yes/No and gender columns become 0/1. InternetService, Contract and PaymentMethod are one-hot encoded. The result is 34 features.
- **Split:** A stratified 70/15/15 train/validation/test split with `random_state=42` gives 4929/1057/1057 rows.
- **Scaling:** A StandardScaler is applied to the 7 continuous features (tenure, MonthlyCharges, LogTotalCharges, AvgMonthlyCharge, ChargeIncrease, NumAddonServices, NumServices). It is **fit on the training set only** and then applied to the validation and test sets. Binary flags stay 0/1.

#### Class Imbalance Handling

- **Method used: Option A, balanced sample weights.** `inspect.signature(MLPClassifier.fit)` in the installed scikit-learn 1.9.1 is `(self, X, y, sample_weight=None)`, so per-sample weights are supported.
- The weights come from `compute_sample_weight("balanced", y_train)`, which gives n_samples / (2 * n_class). That is **0.6806** for each non-churner and **1.8842** for each churner, so one churner counts about 2.77 times as much as one non-churner in the loss.
- The weights are passed only to `fit()` on the **training set**. **No oversampling** was done, and no rows were duplicated in any split. The validation and test sets were not changed in any way.
- `early_stopping=True` holds out its own internal 10% slice of the **training** data to decide when to stop. The shared validation set is never used for training or early stopping. It is used only for the threshold search.

#### Model

`sklearn.neural_network.MLPClassifier`

| Hyperparameter | Value |
|---|---|
| hidden_layer_sizes | (32, 16) (two hidden layers: 34 -> 32 -> 16 -> 1) |
| activation | relu (output: logistic) |
| solver | adam |
| learning_rate / learning_rate_init | constant / 0.001 |
| alpha (L2) | 0.001 |
| batch_size | 64 |
| max_iter (epochs) | 500 |
| early_stopping | True (validation_fraction=0.1 of train, n_iter_no_change=20) |
| epochs actually run | 36 |
| random_state | 42 |
| sample_weight | balanced (class 0: 0.6806, class 1: 1.8842) |

Train ROC-AUC is 0.8666, compared with 0.8541 on test.

#### Baseline Evaluation

Threshold = 0.50, with the model trained using balanced sample weights.

##### Validation (threshold 0.50)

| Metric | Value |
|---|---:|
| Accuracy | 0.7616 |
| Precision | 0.5358 |
| Recall | 0.7722 |
| F1 | 0.6327 |
| F2 | 0.7096 |
| ROC-AUC | 0.8264 |
| PR-AUC (average precision) | 0.6293 |
| False Positives | 188 |
| False Negatives | 64 |

| | Predicted No churn | Predicted Churn |
|---|---:|---:|
| **Actual No churn** | TN = 588 | FP = 188 |
| **Actual Churn** | FN = 64 | TP = 217 |

##### Test (threshold 0.50)

| Metric | Value |
|---|---:|
| Accuracy | 0.7597 |
| Precision | 0.5301 |
| Recall | 0.8179 |
| F1 | 0.6433 |
| F2 | 0.7378 |
| ROC-AUC | 0.8541 |
| PR-AUC (average precision) | 0.6564 |
| False Positives | 203 |
| False Negatives | 51 |

| | Predicted No churn | Predicted Churn |
|---|---:|---:|
| **Actual No churn** | TN = 574 | FP = 203 |
| **Actual Churn** | FN = 51 | TP = 229 |

#### Threshold Optimization

- **Search:** Thresholds from 0.10 to 0.90 in steps of 0.01 (81 values) were tried on the **validation set only**. The test set was not used.
- **Criterion:** The threshold with the highest **F2 score** (beta = 2) was chosen. F2 weights recall 4 times as heavily as precision, which matches the goal that a missed churner costs much more than a false alarm. This is the same rule used for the Logistic Regression and XGBoost models.
- **Selected threshold: 0.48**, with validation F2 = 0.7331 (F2 at 0.50 is 0.7096).

Selected rows from the validation search:

| Threshold | Precision | Recall | F1 | F2 | FN | FP |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.3413 | 0.9609 | 0.5037 | 0.7050 | 11 | 521 |
| 0.20 | 0.3889 | 0.9217 | 0.5470 | 0.7235 | 22 | 407 |
| 0.30 | 0.4286 | 0.8754 | 0.5754 | 0.7244 | 35 | 328 |
| 0.40 | 0.4651 | 0.8292 | 0.5959 | 0.7169 | 48 | 268 |
| **0.48** | 0.5290 | 0.8114 | 0.6404 | 0.7331 | 53 | 203 |
| 0.50 | 0.5358 | 0.7722 | 0.6327 | 0.7096 | 64 | 188 |
| 0.60 | 0.5687 | 0.6477 | 0.6057 | 0.6302 | 99 | 138 |
| 0.70 | 0.6391 | 0.5231 | 0.5753 | 0.5428 | 134 | 83 |

##### Validation (threshold 0.48)

| Metric | Value |
|---|---:|
| Accuracy | 0.7578 |
| Precision | 0.5290 |
| Recall | 0.8114 |
| F1 | 0.6404 |
| F2 | 0.7331 |
| ROC-AUC | 0.8264 |
| PR-AUC (average precision) | 0.6293 |
| False Positives | 203 |
| False Negatives | 53 |

| | Predicted No churn | Predicted Churn |
|---|---:|---:|
| **Actual No churn** | TN = 573 | FP = 203 |
| **Actual Churn** | FN = 53 | TP = 228 |

On validation, false negatives went from 64 to 53, a drop of 11.

#### Final Evaluation

The test set was not used for any choice. It was scored once with the selected threshold of 0.48.

| Metric | Value |
|---|---:|
| Accuracy | 0.7540 |
| Precision | 0.5217 |
| Recall | 0.8571 |
| F1 | 0.6486 |
| F2 | 0.7595 |
| ROC-AUC | 0.8541 |
| PR-AUC (average precision) | 0.6564 |
| False Positives | 220 |
| False Negatives | 40 |

| | Predicted No churn | Predicted Churn |
|---|---:|---:|
| **Actual No churn** | TN = 557 | FP = 220 |
| **Actual Churn** | FN = 40 | TP = 240 |

#### False Negative Reduction

Results on the test set (1057 customers, 280 churners):

| | Threshold 0.50 | Optimized Threshold (0.48) |
|---|---:|---:|
| Recall | 0.8179 | 0.8571 |
| Precision | 0.5301 | 0.5217 |
| F1 | 0.6433 | 0.6486 |
| F2 | 0.7378 | 0.7595 |
| False Negatives | 51 | 40 |
| False Positives | 203 | 220 |
| Accuracy | 0.7597 | 0.7540 |
| ROC-AUC | 0.8541 | 0.8541 |
| PR-AUC | 0.6564 | 0.6564 |

**False negatives fell from 51 to 40, which is 11 fewer missed churners (21.6% fewer).** The cost was +17 false positives (from 203 to 220). ROC-AUC and PR-AUC do not depend on the threshold, so they are the same in both columns.

#### Observations

- **Churn recall:** With balanced sample weights, the MLP already catches 81.8% of test churners at the default 0.50 threshold (229 of 280). At the threshold of 0.48 chosen on validation, it catches 85.7% (240 of 280). The earlier unweighted MLP (32,16) reached only 0.529 recall at 0.50 on the older 80/20 split (see `.claude/memory.md`). That is a different split, so the comparison is only indicative, but the gap is large.
- **False-negative reduction:** Moving from 0.50 to 0.48 removed 11 missed churners on test (51 -> 40, 21.6% fewer). Validation showed the same direction (64 -> 53). The selected threshold is only slightly below 0.50. Balanced weighting already moves the predicted probabilities upward, so most of the gain in recall comes from the weighting and the threshold adds a smaller second step.
- **Precision/recall tradeoff:** The 11 fewer false negatives cost 17 more false positives (203 -> 220). Precision fell from 0.530 to 0.522, and accuracy fell from 0.760 to 0.754. F1 (0.643 -> 0.649) and F2 (0.738 -> 0.759) both went up. Roughly half of the customers flagged as churners do churn. That is acceptable when a retention offer costs much less than a lost customer.
- **Impact of imbalance handling:** Weighting churners about 2.77 times as heavily changes where the model sets its operating point, not how well it ranks customers. Test ROC-AUC is 0.854 and PR-AUC is 0.656, both well above the 0.265 PR-AUC of a random model. The lower accuracy compared with the unweighted baseline is expected and does not mean the model got worse.
- **Generalization:** Train ROC-AUC is 0.867, compared with 0.826 on validation and 0.854 on test. The small network, L2 penalty and early stopping (stopped after 36 epochs) keep overfitting low. The validation AUC is a little lower than the test AUC, which reflects normal variation between two samples of about 1,050 customers each.
- **Suitability for the cost-sensitive stage:** The MLP fits this stage. It supports sample weights directly, its probabilities give a usable threshold, and it reaches high churn recall with a PR-AUC in a competitive range. Its weaknesses are that it is harder to explain than Logistic Regression and that results vary somewhat with `random_state` because of the random weight initialization. For SHAP it needs KernelExplainer or DeepExplainer instead of fast exact explainers. It is a reasonable candidate, but it should be chosen over the Logistic Regression and XGBoost models only if it clearly beats them on test recall/F2 and PR-AUC under the same threshold rule.

### XGBoost – Cost-Sensitive Churn Prediction

#### Dataset

IBM Telco Customer Churn (`data/data.csv`): 7,043 customers and 21 columns (customer ID, 19 attributes and the target `Churn`, Yes/No). `eda.py` cleans it into `data/data_clean.csv` and `features.py` builds the model inputs in `data/processed/`. This model uses the unscaled `X_*_raw.csv` feature files (34 features) with `y_*.csv` (1 = churn).

#### Class Distribution

| Split | Rows | No Churn (0) | Churn (1) | Churn rate |
|---|---:|---:|---:|---:|
| Train | 4929 | 3621 | 1308 | 26.5% |
| Validation | 1057 | 776 | 281 | 26.6% |
| Test | 1057 | 777 | 280 | 26.5% |

Roughly 73.5% / 26.5%. The split is stratified 70/15/15 with `random_state=42`, so all three sets keep the same churn rate.

#### Preprocessing

- **Missing values:** the only missing values are 11 blank `TotalCharges` entries, all for customers with `tenure == 0` (not yet billed). `eda.py` fills them with 0.
- **Duplicates:** there are no duplicate rows, so none are removed. `customerID` is dropped as an identifier.
- **Feature engineering** (`features.py`): "No internet service" / "No phone service" are collapsed to "No". Added `AvgMonthlyCharge`, `ChargeIncrease`, `NumAddonServices`, `NumServices`, `IsAutoPayment`, `IsNewCustomer` (tenure <= 6), `LivesAlone`, `FiberNoSupport` and `LogTotalCharges` (which replaces `TotalCharges`).
- **Encoding:** binary Yes/No and gender columns become 0/1; `InternetService`, `Contract` and `PaymentMethod` are one-hot encoded. That gives 34 numeric features.
- **No scaling:** gradient-boosted trees split on thresholds and are invariant to monotonic rescaling, so the raw (unscaled) features are used.
- **Leakage prevention:** the split is made before any fitting. Early stopping, configuration selection and threshold selection use only the validation set; the test set is scored once at the end.

#### Class Imbalance Handling

Calculated from the training labels (3621 negatives, 1308 positives):

    scale_pos_weight = 3621 / 1308 = 2.7683

XGBoost multiplies the gradient/hessian of every positive (churn) example by this weight, so the total loss contribution of churners equals that of non-churners. Without it the loss is dominated by the 73.5% majority class and the model under-predicts churn, which shows up as missed churners (false negatives). Weighting shifts predicted probabilities upward for churners and is the built-in cost-sensitive mechanism; the decision threshold is then tuned separately on validation data.

#### Model

`xgboost.XGBClassifier` (xgboost 3.4.1). The earlier baseline overfit (train AUC 0.919 vs test 0.842), so this version uses shallower trees, a lower learning rate, row/column subsampling, a minimum child weight, L2 regularization and early stopping on the validation set.

Final hyperparameters:

| Parameter | Value |
|---|---|
| objective | binary:logistic |
| max_depth | 3 |
| learning_rate | 0.05 |
| min_child_weight | 5 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_lambda (L2) | 5.0 |
| reg_alpha (L1) | 0.0 |
| gamma | 0.0 |
| scale_pos_weight | 2.7683 |
| n_estimators (max) | 1000 |
| early_stopping_rounds | 50 (on validation) |
| eval_metric | aucpr |
| tree_method | hist |
| random_state | 42 |
| **best_iteration** | **112** (113 trees used) |

Lightweight tuning: six configurations (`max_depth` in {2, 3, 4} x `min_child_weight` in {5, 10}), each early-stopped on validation PR-AUC. The configuration with the highest validation PR-AUC was kept.

| max_depth | min_child_weight | best_iteration | Train ROC-AUC | Val ROC-AUC | Val PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 215 | 0.8664 | 0.8319 | 0.6258 |
| 2 | 10 | 113 | 0.8588 | 0.8309 | 0.6239 |
| 3 | 5 | 112 | 0.8710 | 0.8313 | 0.6267 |
| 3 | 10 | 123 | 0.8724 | 0.8315 | 0.6248 |
| 4 | 5 | 176 | 0.8988 | 0.8285 | 0.6224 |
| 4 | 10 | 42 | 0.8659 | 0.8284 | 0.6206 |

Generalization of the selected model (ROC-AUC): train **0.8710**, validation **0.8313**, test **0.8546** (train-test gap 0.0164, versus 0.077 for the baseline).

#### Baseline Evaluation

Threshold = 0.50 (class-weighted model, default cut-off).

| Set | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.7483 | 0.5176 | 0.7865 | 0.6243 | 0.7124 | 0.8313 | 0.6267 | 206 | 60 |
| Test | 0.7455 | 0.5121 | 0.8286 | 0.6330 | 0.7374 | 0.8546 | 0.6665 | 221 | 48 |

Test confusion matrix (threshold 0.50):

| | Pred No Churn | Pred Churn |
|---|---:|---:|
| **Actual No Churn** | 556 (TN) | 221 (FP) |
| **Actual Churn** | 48 (FN) | 232 (TP) |

#### Threshold Optimization

- **Validation-set threshold search:** predicted churn probabilities on the validation set (n = 1057) were thresholded at every value from 0.10 to 0.90 in steps of 0.01. The test set was not used.
- **Optimization criterion:** F2 score (F-beta with beta = 2), which weights recall four times as heavily as precision. This matches the business cost: a missed churner (FN) is a lost customer, while a false alarm (FP) only costs a retention offer. The same rule is used for the Logistic Regression and MLP models so the three are comparable.
- **Selected threshold:** **0.19** (validation F2 = 0.7337, versus 0.7124 at 0.50).

Validation metrics at both thresholds:

| Set | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val @ 0.50 | 0.7483 | 0.5176 | 0.7865 | 0.6243 | 0.7124 | 0.8313 | 0.6267 | 206 | 60 |
| Val @ 0.19 | 0.5904 | 0.3886 | 0.9431 | 0.5504 | 0.7337 | 0.8313 | 0.6267 | 417 | 16 |

#### Final Evaluation

The untouched test set (n = 1057, 280 churners), scored once with the selected threshold **0.19**:

| Set | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test @ 0.19 | 0.5866 | 0.3877 | 0.9679 | 0.5536 | 0.7449 | 0.8546 | 0.6665 | 428 | 9 |

Test confusion matrix (threshold 0.19):

| | Pred No Churn | Pred Churn |
|---|---:|---:|
| **Actual No Churn** | 349 (TN) | 428 (FP) |
| **Actual Churn** | 9 (FN) | 271 (TP) |

#### False Negative Reduction

Test set, same model, threshold 0.50 vs the validation-selected threshold 0.19:

| | Threshold 0.50 | Optimized Threshold (0.19) |
|---|---:|---:|
| Recall | 0.8286 | 0.9679 |
| Precision | 0.5121 | 0.3877 |
| F1 | 0.6330 | 0.5536 |
| F2 | 0.7374 | 0.7449 |
| False Negatives | 48 | 9 |
| False Positives | 221 | 428 |

- False negatives: 48 -> 9 (**+39** churners caught, a 81.2% reduction in missed churners).
- False positives: 221 -> 428 (+207).
- Recall changes by +0.1393, precision by -0.1244, F2 by +0.0075.
- For reference, the unweighted baseline XGBoost at 0.50 had test recall 0.511 (on the earlier 80/20 split, so not directly comparable).

#### Observations

- **Churn recall:** class weighting alone already lifts test recall to 0.829 at threshold 0.50, compared with about 0.51 for the unweighted baseline. With the F2-optimized threshold, test recall is 0.968: the model flags 271 of the 280 test churners.
- **False-negative reduction:** moving from 0.50 to 0.19 changes missed churners from 48 to 9 (81.2% fewer). The threshold was chosen on validation data only, so this is an honest estimate of how the rule transfers to unseen customers.
- **Precision/recall tradeoff:** the extra recall costs precision (0.512 -> 0.388) and +207 false positives. Accuracy moves from 0.746 to 0.587, which is expected and acceptable because accuracy is not the objective. Because `scale_pos_weight` already pushes probabilities upward, the F2-optimal threshold is low (0.19) and the trade is steep: about 5.3 extra false positives per extra churner caught. Whether that is worth it depends on the FN:FP cost ratio; F2 implicitly assumes recall matters roughly four times as much as precision. If retention offers are expensive, a threshold nearer 0.50 (already recall 0.829) may be the better operating point.
- **Generalization:** train/val/test ROC-AUC is 0.871 / 0.831 / 0.855. The train-test gap (0.016) is much smaller than the baseline's 0.077, so the shallower trees, subsampling, regularization and early stopping (stopping at iteration 112) removed most of the overfitting. Validation AUC is slightly below test AUC; with about 280 churners per split, a difference of this size is within normal sampling variation between the two held-out sets. Test PR-AUC is 0.666 (churn base rate 0.265).
- **Suitability for the cost-sensitive stage:** XGBoost is a good fit. It supports class weighting natively, its ranking quality (test ROC-AUC 0.855) is in line with the baseline models on this dataset (0.84-0.85), the threshold can be moved freely to match the business cost ratio, and TreeExplainer gives exact, fast SHAP values for the explainability deliverable. Since the baseline models all ranked customers about equally well, the final choice between models should rest on the cost-based comparison on this shared split and on interpretability, not on AUC alone.

## 5. Cost-Sensitive Analysis

### Cost-Sensitive Model Comparison

Costs: C_FN = 500 (missed churner), C_FP = 100 (unneeded retention offer). These are placeholders; rerun
the per-model `cost_<model>.py --c-fn N --c-fp M` scripts and then this one with the same flags for real business costs.

Each model's threshold was chosen on the validation set only (minimum validation cost). The model is
**selected by validation cost**; the test set is used once for the final report.

#### Results (sorted by validation cost)

| Model | Threshold | Val cost | Test cost | Test cost/customer | Test FN | Test FP | Test recall |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.45 | 46,600 | 44,600 | 42.19 | 40 | 246 | 0.857 |
| MLP | 0.48 | 46,800 | 42,000 | 39.74 | 40 | 220 | 0.857 |
| XGBoost | 0.44 | 48,700 | 45,000 | 42.57 | 39 | 255 | 0.861 |

Test reference baselines: target nobody = 140,000, target everyone = 77,700.

#### Selected model

**Logistic Regression** at threshold 0.45 (lowest validation cost).
Test cost 44,600 (42.19 per customer), a
68.1% saving over targeting nobody.

#### Are the differences real? (paired bootstrap on test, 5000 resamples)

| Comparison | Observed diff | 95% CI low | 95% CI high | Significant |
|---|---|---|---|---|
| Logistic Regression - MLP | 2,600 | -1,000 | 6,200 | False |
| Logistic Regression - XGBoost | -400 | -3,600 | 2,800 | False |
| MLP - XGBoost | -3,000 | -6,700 | 700 | False |

A difference is significant only if its 95% CI excludes 0.

### Logistic Regression – Cost-Sensitive Analysis

Generated by `venv/bin/python src/churn/cost/cost_logistic_regression.py --c-fn 500 --c-fp 100` (shared logic in `src/churn/cost/core.py`). The model is not retrained: the saved validation/test probabilities in `artifacts/logistic_regression_probs.csv` are reused.

#### Cost Assumptions

| Outcome | Cost |
|---|---:|
| False negative (churner not targeted, customer lost) | C_FN = 500 |
| False positive (retention offer to a non-churner) | C_FP = 100 |
| True positive / true negative | 0 |

- Total cost = FN x C_FN + FP x C_FP; cost per customer = total / n. Ratio C_FN / C_FP = 5.
- **These defaults are placeholders, not business figures.** C_FN = 500 approximates lost revenue (~8 months x ~65 average monthly charge); C_FP = 100 approximates a retention offer. Both are set with `--c-fn` and `--c-fp`.
- Simplification: a targeted churner is assumed to be retained and the offer cost on true churners is ignored (TP cost 0).

#### Method (validation-only selection)

- Model: Logistic Regression with `class_weight="balanced"`, C=1, 34 features. Stratified 70/15/15 split, `random_state=42`.
- Threshold grid 0.01 to 0.99 (step 0.01). On the **validation** split (n=1057) FN, FP and cost are computed at each threshold and the minimum-cost threshold is chosen (ties -> lower threshold).
- Theoretical Bayes-optimal threshold for *calibrated* probabilities: C_FP / (C_FP + C_FN) = 100 / (100 + 500) = **0.1667**. The model was trained with class weighting, which inflates churn probabilities above the true 26.5% base rate, so the swept threshold can differ from it until the probabilities are calibrated (see `calibration_report.md`).
- Three thresholds are scored **once each** on test (n=1057): 0.50, the previous F2 threshold (0.45, from `logistic_regression.joblib:threshold`) and the validation cost-optimal threshold. Accuracy is reported but never optimised.

#### Validation Cost Curve

![Validation cost curve](plots/cost_curve_logistic_regression.png)

| Threshold (validation) | FN | FP | Total cost | Cost / customer |
|---|---:|---:|---:|---:|
| 0.50 | 64 | 199 | 51,900 | 49.10 |
| Previous F2 (0.45) | 48 | 226 | 46,600 | 44.09 |
| **Cost-optimal (0.45)** | 48 | 226 | 46,600 | 44.09 |
| Theoretical (0.1667) | 16 | 447 | 52,700 | 49.86 |

Validation-optimal threshold: **0.45**, minimum validation cost **46,600** (44.09 per customer).

#### Test Results

Test ROC-AUC = **0.8573**, PR-AUC (average precision) = **0.6788**. Positives = 280, negatives = 777.

| Policy | Thr | TN | FP | FN | TP | Recall | Precision | F1 | F2 | Accuracy | Total cost | Cost / cust. | Savings vs nobody |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default 0.50 | 0.50 | 561 | 216 | 53 | 227 | 0.811 | 0.512 | 0.628 | 0.726 | 0.746 | 48,100 | 45.51 | 91,900 (65.6%) |
| Previous F2 | 0.45 | 531 | 246 | 40 | 240 | 0.857 | 0.494 | 0.627 | 0.747 | 0.729 | 44,600 | 42.19 | 95,400 (68.1%) |
| **Cost-optimal (val)** | 0.45 | 531 | 246 | 40 | 240 | 0.857 | 0.494 | 0.627 | 0.747 | 0.729 | 44,600 | 42.19 | 95,400 (68.1%) |
| Baseline: target nobody | – | 777 | 0 | 280 | 0 | 0.000 | – | – | – | 0.735 | 140,000 | 132.45 | 0 (0.0%) |
| Baseline: target everyone | – | 0 | 777 | 0 | 280 | 1.000 | 0.265 | – | – | 0.265 | 77,700 | 73.51 | 62,300 (44.5%) |

#### Sensitivity to Cost Ratio

C_FP = 100 fixed, C_FN = ratio x C_FP. For each ratio the threshold is re-selected on validation by minimum cost, then scored once on test.

| C_FN | Ratio | Theoretical thr | Val-selected thr | Test cost | Cost / cust. | Test FN | Test FP | Test recall | Test precision | Target-nobody cost | Target-everyone cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0.500 | 0.73 | 20,200 | 19.11 | 127 | 75 | 0.546 | 0.671 | 28,000 | 77,700 |
| 200 | 2 | 0.333 | 0.57 | 31,400 | 29.71 | 69 | 176 | 0.754 | 0.545 | 56,000 | 77,700 |
| 300 | 3 | 0.250 | 0.45 | 36,600 | 34.63 | 40 | 246 | 0.857 | 0.494 | 84,000 | 77,700 |
| 500 | 5 | 0.167 | 0.45 | 44,600 | 42.19 | 40 | 246 | 0.857 | 0.494 | 140,000 | 77,700 |
| 1,000 | 10 | 0.091 | 0.13 | 51,500 | 48.72 | 3 | 485 | 0.989 | 0.364 | 280,000 | 77,700 |
| 2,000 | 20 | 0.048 | 0.08 | 56,300 | 53.26 | 0 | 563 | 1.000 | 0.332 | 560,000 | 77,700 |

#### Observations

- The validation cost-optimal threshold is **0.45**, versus the theoretical 0.1667. Class weighting multiplies the model's odds by roughly 2.77 (train negatives / positives), which puts the theoretical threshold at about 0.356 on the weighted probability scale; the rest of the gap reflects imperfect calibration and validation noise.
- The validation cost curve is flat near its minimum: 11 of 99 grid thresholds (0.33 to 0.46) are within 5% of the minimum cost. With only 281 validation churners, the exact optimum is noisy.
- On test, cost is 48,100 at 0.50, 44,600 at the previous F2 threshold (0.45) and 44,600 at the cost-optimal threshold (0.45). The cost-optimal threshold coincides with the F2 threshold at these costs.
- The cost-optimal threshold catches 240 of 280 churners (recall 0.857, precision 0.494) and saves 95,400 (68.1%) vs targeting nobody and 33,100 vs targeting everyone. Accuracy is 0.729 vs 0.746 at 0.50; it is not the objective.
- As C_FN/C_FP rises from 1 to 20, the selected threshold moves 0.73 -> 0.57 -> 0.45 -> 0.45 -> 0.13 -> 0.08 and test recall from 0.546 to 1.000. The decision is driven by the cost ratio, so the placeholder costs must be replaced with real estimates before deployment.

### MLP – Cost-Sensitive Analysis

Generated by `venv/bin/python src/churn/cost/cost_mlp.py --c-fn 500 --c-fp 100` (shared logic in `src/churn/cost/core.py`). The model is not retrained: the saved validation/test probabilities in `artifacts/mlp_probs.csv` are reused.

#### Cost Assumptions

| Outcome | Cost |
|---|---:|
| False negative (churner not targeted, customer lost) | C_FN = 500 |
| False positive (retention offer to a non-churner) | C_FP = 100 |
| True positive / true negative | 0 |

- Total cost = FN x C_FN + FP x C_FP; cost per customer = total / n. Ratio C_FN / C_FP = 5.
- **These defaults are placeholders, not business figures.** C_FN = 500 approximates lost revenue (~8 months x ~65 average monthly charge); C_FP = 100 approximates a retention offer. Both are set with `--c-fn` and `--c-fp`.
- Simplification: a targeted churner is assumed to be retained and the offer cost on true churners is ignored (TP cost 0).

#### Method (validation-only selection)

- Model: MLP (32-16, relu, adam) trained with balanced sample weights, 34 features. Stratified 70/15/15 split, `random_state=42`.
- Threshold grid 0.01 to 0.99 (step 0.01). On the **validation** split (n=1057) FN, FP and cost are computed at each threshold and the minimum-cost threshold is chosen (ties -> lower threshold).
- Theoretical Bayes-optimal threshold for *calibrated* probabilities: C_FP / (C_FP + C_FN) = 100 / (100 + 500) = **0.1667**. The model was trained with class weighting, which inflates churn probabilities above the true 26.5% base rate, so the swept threshold can differ from it until the probabilities are calibrated (see `calibration_report.md`).
- Three thresholds are scored **once each** on test (n=1057): 0.50, the previous F2 threshold (0.48, from `mlp.joblib:threshold`) and the validation cost-optimal threshold. Accuracy is reported but never optimised.

#### Validation Cost Curve

![Validation cost curve](plots/cost_curve_mlp.png)

| Threshold (validation) | FN | FP | Total cost | Cost / customer |
|---|---:|---:|---:|---:|
| 0.50 | 64 | 188 | 50,800 | 48.06 |
| Previous F2 (0.48) | 53 | 203 | 46,800 | 44.28 |
| **Cost-optimal (0.48)** | 53 | 203 | 46,800 | 44.28 |
| Theoretical (0.1667) | 19 | 438 | 53,300 | 50.43 |

Validation-optimal threshold: **0.48**, minimum validation cost **46,800** (44.28 per customer).

#### Test Results

Test ROC-AUC = **0.8541**, PR-AUC (average precision) = **0.6564**. Positives = 280, negatives = 777.

| Policy | Thr | TN | FP | FN | TP | Recall | Precision | F1 | F2 | Accuracy | Total cost | Cost / cust. | Savings vs nobody |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default 0.50 | 0.50 | 574 | 203 | 51 | 229 | 0.818 | 0.530 | 0.643 | 0.738 | 0.760 | 45,800 | 43.33 | 94,200 (67.3%) |
| Previous F2 | 0.48 | 557 | 220 | 40 | 240 | 0.857 | 0.522 | 0.649 | 0.759 | 0.754 | 42,000 | 39.74 | 98,000 (70.0%) |
| **Cost-optimal (val)** | 0.48 | 557 | 220 | 40 | 240 | 0.857 | 0.522 | 0.649 | 0.759 | 0.754 | 42,000 | 39.74 | 98,000 (70.0%) |
| Baseline: target nobody | – | 777 | 0 | 280 | 0 | 0.000 | – | – | – | 0.735 | 140,000 | 132.45 | 0 (0.0%) |
| Baseline: target everyone | – | 0 | 777 | 0 | 280 | 1.000 | 0.265 | – | – | 0.265 | 77,700 | 73.51 | 62,300 (44.5%) |

#### Sensitivity to Cost Ratio

C_FP = 100 fixed, C_FN = ratio x C_FP. For each ratio the threshold is re-selected on validation by minimum cost, then scored once on test.

| C_FN | Ratio | Theoretical thr | Val-selected thr | Test cost | Cost / cust. | Test FN | Test FP | Test recall | Test precision | Target-nobody cost | Target-everyone cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0.500 | 0.68 | 20,700 | 19.58 | 113 | 94 | 0.596 | 0.640 | 28,000 | 77,700 |
| 200 | 2 | 0.333 | 0.48 | 30,000 | 28.38 | 40 | 220 | 0.857 | 0.522 | 56,000 | 77,700 |
| 300 | 3 | 0.250 | 0.48 | 34,000 | 32.17 | 40 | 220 | 0.857 | 0.522 | 84,000 | 77,700 |
| 500 | 5 | 0.167 | 0.48 | 42,000 | 39.74 | 40 | 220 | 0.857 | 0.522 | 140,000 | 77,700 |
| 1,000 | 10 | 0.091 | 0.19 | 50,900 | 48.16 | 9 | 419 | 0.968 | 0.393 | 280,000 | 77,700 |
| 2,000 | 20 | 0.048 | 0.04 | 66,200 | 62.63 | 0 | 662 | 1.000 | 0.297 | 560,000 | 77,700 |

#### Observations

- The validation cost-optimal threshold is **0.48**, versus the theoretical 0.1667. Class weighting multiplies the model's odds by roughly 2.77 (train negatives / positives), which puts the theoretical threshold at about 0.356 on the weighted probability scale; the rest of the gap reflects imperfect calibration and validation noise.
- The validation cost curve is flat near its minimum: 6 of 99 grid thresholds (0.43 to 0.48) are within 5% of the minimum cost. With only 281 validation churners, the exact optimum is noisy.
- On test, cost is 45,800 at 0.50, 42,000 at the previous F2 threshold (0.48) and 42,000 at the cost-optimal threshold (0.48). The cost-optimal threshold coincides with the F2 threshold at these costs.
- The cost-optimal threshold catches 240 of 280 churners (recall 0.857, precision 0.522) and saves 98,000 (70.0%) vs targeting nobody and 35,700 vs targeting everyone. Accuracy is 0.754 vs 0.760 at 0.50; it is not the objective.
- As C_FN/C_FP rises from 1 to 20, the selected threshold moves 0.68 -> 0.48 -> 0.48 -> 0.48 -> 0.19 -> 0.04 and test recall from 0.596 to 1.000. The decision is driven by the cost ratio, so the placeholder costs must be replaced with real estimates before deployment.

### XGBoost – Cost-Sensitive Analysis

Generated by `venv/bin/python src/churn/cost/cost_xgboost.py --c-fn 500 --c-fp 100` (shared logic in `src/churn/cost/core.py`). The model is not retrained: the saved validation/test probabilities in `artifacts/xgboost_probs.csv` are reused.

#### Cost Assumptions

| Outcome | Cost |
|---|---:|
| False negative (churner not targeted, customer lost) | C_FN = 500 |
| False positive (retention offer to a non-churner) | C_FP = 100 |
| True positive / true negative | 0 |

- Total cost = FN x C_FN + FP x C_FP; cost per customer = total / n. Ratio C_FN / C_FP = 5.
- **These defaults are placeholders, not business figures.** C_FN = 500 approximates lost revenue (~8 months x ~65 average monthly charge); C_FP = 100 approximates a retention offer. Both are set with `--c-fn` and `--c-fp`.
- Simplification: a targeted churner is assumed to be retained and the offer cost on true churners is ignored (TP cost 0).

#### Method (validation-only selection)

- Model: XGBoost (depth 3, 113 trees, `scale_pos_weight` ≈ 2.77), 34 features. Stratified 70/15/15 split, `random_state=42`.
- Threshold grid 0.01 to 0.99 (step 0.01). On the **validation** split (n=1057) FN, FP and cost are computed at each threshold and the minimum-cost threshold is chosen (ties -> lower threshold).
- Theoretical Bayes-optimal threshold for *calibrated* probabilities: C_FP / (C_FP + C_FN) = 100 / (100 + 500) = **0.1667**. The model was trained with class weighting, which inflates churn probabilities above the true 26.5% base rate, so the swept threshold can differ from it until the probabilities are calibrated (see `calibration_report.md`).
- Three thresholds are scored **once each** on test (n=1057): 0.50, the previous F2 threshold (0.19, from `xgboost_metrics.json:threshold`) and the validation cost-optimal threshold. Accuracy is reported but never optimised.

#### Validation Cost Curve

![Validation cost curve](plots/cost_curve_xgboost.png)

| Threshold (validation) | FN | FP | Total cost | Cost / customer |
|---|---:|---:|---:|---:|
| 0.50 | 60 | 206 | 50,600 | 47.87 |
| Previous F2 (0.19) | 16 | 417 | 49,700 | 47.02 |
| **Cost-optimal (0.44)** | 48 | 247 | 48,700 | 46.07 |
| Theoretical (0.1667) | 15 | 448 | 52,300 | 49.48 |

Validation-optimal threshold: **0.44**, minimum validation cost **48,700** (46.07 per customer).

#### Test Results

Test ROC-AUC = **0.8546**, PR-AUC (average precision) = **0.6665**. Positives = 280, negatives = 777.

| Policy | Thr | TN | FP | FN | TP | Recall | Precision | F1 | F2 | Accuracy | Total cost | Cost / cust. | Savings vs nobody |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default 0.50 | 0.50 | 556 | 221 | 48 | 232 | 0.829 | 0.512 | 0.633 | 0.737 | 0.746 | 46,100 | 43.61 | 93,900 (67.1%) |
| Previous F2 | 0.19 | 349 | 428 | 9 | 271 | 0.968 | 0.388 | 0.554 | 0.745 | 0.587 | 47,300 | 44.75 | 92,700 (66.2%) |
| **Cost-optimal (val)** | 0.44 | 522 | 255 | 39 | 241 | 0.861 | 0.486 | 0.621 | 0.746 | 0.722 | 45,000 | 42.57 | 95,000 (67.9%) |
| Baseline: target nobody | – | 777 | 0 | 280 | 0 | 0.000 | – | – | – | 0.735 | 140,000 | 132.45 | 0 (0.0%) |
| Baseline: target everyone | – | 0 | 777 | 0 | 280 | 1.000 | 0.265 | – | – | 0.265 | 77,700 | 73.51 | 62,300 (44.5%) |

#### Sensitivity to Cost Ratio

C_FP = 100 fixed, C_FN = ratio x C_FP. For each ratio the threshold is re-selected on validation by minimum cost, then scored once on test.

| C_FN | Ratio | Theoretical thr | Val-selected thr | Test cost | Cost / cust. | Test FN | Test FP | Test recall | Test precision | Target-nobody cost | Target-everyone cost |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0.500 | 0.72 | 21,100 | 19.96 | 130 | 81 | 0.536 | 0.649 | 28,000 | 77,700 |
| 200 | 2 | 0.333 | 0.52 | 30,500 | 28.86 | 51 | 203 | 0.818 | 0.530 | 56,000 | 77,700 |
| 300 | 3 | 0.250 | 0.52 | 35,600 | 33.68 | 51 | 203 | 0.818 | 0.530 | 84,000 | 77,700 |
| 500 | 5 | 0.167 | 0.44 | 45,000 | 42.57 | 39 | 255 | 0.861 | 0.486 | 140,000 | 77,700 |
| 1,000 | 10 | 0.091 | 0.15 | 53,300 | 50.43 | 7 | 463 | 0.975 | 0.371 | 280,000 | 77,700 |
| 2,000 | 20 | 0.048 | 0.08 | 56,000 | 52.98 | 0 | 560 | 1.000 | 0.333 | 560,000 | 77,700 |

#### Observations

- The validation cost-optimal threshold is **0.44**, versus the theoretical 0.1667. Class weighting multiplies the model's odds by roughly 2.77 (train negatives / positives), which puts the theoretical threshold at about 0.356 on the weighted probability scale; the rest of the gap reflects imperfect calibration and validation noise.
- The validation cost curve is flat near its minimum: 31 of 99 grid thresholds (0.18 to 0.52) are within 5% of the minimum cost, and thresholds 0.44, 0.45 tie exactly (lowest kept). With only 281 validation churners, the exact optimum is noisy.
- On test, cost is 46,100 at 0.50, 47,300 at the previous F2 threshold (0.19) and 45,000 at the cost-optimal threshold (0.44).
- The cost-optimal threshold catches 241 of 280 churners (recall 0.861, precision 0.486) and saves 95,000 (67.9%) vs targeting nobody and 32,700 vs targeting everyone. Accuracy is 0.722 vs 0.746 at 0.50; it is not the objective.
- As C_FN/C_FP rises from 1 to 20, the selected threshold moves 0.72 -> 0.52 -> 0.52 -> 0.44 -> 0.15 -> 0.08 and test recall from 0.536 to 1.000. The decision is driven by the cost ratio, so the placeholder costs must be replaced with real estimates before deployment.

## 6. Probability Calibration

### Probability Calibration and the Textbook Threshold

Generated by `venv/bin/python src/churn/cost/calibration.py --c-fn 500 --c-fp 100`. Costs are the same placeholders as the rest of the pipeline.

#### Question

With calibrated probabilities, the Bayes-optimal rule is to target a customer when P(churn) >= C_FP / (C_FP + C_FN) = 0.1667. All three models were trained with class weighting, which inflates their probabilities, so so far the threshold has been swept on validation instead. Does calibration make the textbook threshold as good as the swept one?

#### Method

- **Calibrators never see validation or test.** For each model, 5-fold stratified CV on the training set (n=4929, same hyperparameters as the final model) produces out-of-fold probabilities. Platt scaling (logistic regression on the log-odds) and isotonic regression are fitted on those, then applied to the final model's saved validation and test probabilities.
- Per-fold details: LR and MLP refit the StandardScaler on each fold's training part. XGBoost uses the final model's tree count (113) instead of early stopping, because the final model was early-stopped on validation.
- Validation is used only to sweep the threshold (grid 0.01-0.99, ties -> lower), exactly as in the cost analysis. Test is scored once per (model, calibration, cost ratio).
- Calibration metrics: Brier score and expected calibration error (ECE, 10 equal-width bins, count-weighted |observed - predicted|).
- 'Within noise' means the 95% paired-bootstrap CI (5000 test resamples, seed 42) of (textbook cost - swept cost) contains 0.

#### Calibration quality (test)

| Model | Calibration | Brier | ECE | Log loss | ROC-AUC | Mean predicted | Actual churn rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Uncalibrated | 0.1612 | 0.1498 | 0.4767 | 0.8573 | 0.415 | 0.265 |
| Logistic Regression | Platt (sigmoid) | 0.1314 | 0.0282 | 0.4002 | 0.8573 | 0.269 | 0.265 |
| Logistic Regression | Isotonic | 0.1303 | 0.0102 | 0.3982 | 0.8582 | 0.269 | 0.265 |
| MLP | Uncalibrated | 0.1584 | 0.1402 | 0.4726 | 0.8541 | 0.405 | 0.265 |
| MLP | Platt (sigmoid) | 0.1338 | 0.0274 | 0.4066 | 0.8541 | 0.252 | 0.265 |
| MLP | Isotonic | 0.1339 | 0.0294 | 0.4061 | 0.8540 | 0.250 | 0.265 |
| XGBoost | Uncalibrated | 0.1602 | 0.1470 | 0.4771 | 0.8546 | 0.412 | 0.265 |
| XGBoost | Platt (sigmoid) | 0.1327 | 0.0197 | 0.4055 | 0.8546 | 0.268 | 0.265 |
| XGBoost | Isotonic | 0.1326 | 0.0161 | 0.4050 | 0.8542 | 0.270 | 0.265 |

Validation shows the same pattern:

| Model | Calibration | Val Brier | Val ECE |
|---|---|---:|---:|
| Logistic Regression | Uncalibrated | 0.1645 | 0.1375 |
| Logistic Regression | Platt (sigmoid) | 0.1377 | 0.0186 |
| Logistic Regression | Isotonic | 0.1383 | 0.0249 |
| MLP | Uncalibrated | 0.1655 | 0.1281 |
| MLP | Platt (sigmoid) | 0.1420 | 0.0320 |
| MLP | Isotonic | 0.1436 | 0.0365 |
| XGBoost | Uncalibrated | 0.1658 | 0.1360 |
| XGBoost | Platt (sigmoid) | 0.1407 | 0.0312 |
| XGBoost | Isotonic | 0.1407 | 0.0202 |

![Logistic Regression reliability diagram](plots/calibration_logistic_regression.png)

![MLP reliability diagram](plots/calibration_mlp.png)

![XGBoost reliability diagram](plots/calibration_xgboost.png)

#### Textbook vs swept threshold at C_FN = 500, C_FP = 100

Gap = test cost at the textbook threshold - test cost at the validation-swept threshold (positive = textbook is worse).

| Model | Calibration | Swept thr | Test cost (swept) | Textbook thr | Test cost (textbook) | Gap | Gap % | 95% CI of gap | Within noise |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Logistic Regression | Uncalibrated | 0.45 | 44,600 | 0.1667 | 48,800 | +4,200 | +9.4% | [-2,300, +10,100] | yes |
| Logistic Regression | Platt (sigmoid) | 0.23 | 44,600 | 0.1667 | 43,500 | -1,100 | -2.5% | [-5,100, +2,700] | yes |
| Logistic Regression | Isotonic | 0.18 | 44,100 | 0.1667 | 42,300 | -1,800 | -4.1% | [-6,300, +2,300] | yes |
| MLP | Uncalibrated | 0.48 | 42,000 | 0.1667 | 48,500 | +6,500 | +15.5% | [+198, +12,400] | **no** |
| MLP | Platt (sigmoid) | 0.24 | 42,300 | 0.1667 | 43,400 | +1,100 | +2.6% | [-2,700, +4,500] | yes |
| MLP | Isotonic | 0.12 | 44,400 | 0.1667 | 43,500 | -900 | -2.0% | [-3,600, +2,200] | yes |
| XGBoost | Uncalibrated | 0.44 | 45,000 | 0.1667 | 48,600 | +3,600 | +8.0% | [-2,700, +9,500] | yes |
| XGBoost | Platt (sigmoid) | 0.24 | 45,300 | 0.1667 | 42,400 | -2,900 | -6.4% | [-7,302, +1,200] | yes |
| XGBoost | Isotonic | 0.17 | 43,800 | 0.1667 | 43,800 | +0 | +0.0% | [+0, +0] | yes |

#### Across cost ratios (C_FP = 100, C_FN = ratio x C_FP)

Each cell: validation-swept threshold, then the test-cost gap of the textbook threshold (gap %); `*` = gap outside the bootstrap 95% CI (textbook significantly different).

##### Logistic Regression

| Ratio | Textbook thr | Uncalibrated | Platt (sigmoid) | Isotonic |
|---:|---:|---|---|---|
| 1 | 0.500 | 0.73, +6,700 (+33.2%) `*` | 0.49, +0 (+0.0%) | 0.47, +200 (+1.0%) |
| 2 | 0.333 | 0.57, +4,900 (+15.6%) `*` | 0.32, -100 (-0.3%) | 0.38, -2,100 (-6.6%) `*` |
| 3 | 0.250 | 0.45, +4,100 (+11.2%) `*` | 0.23, +1,000 (+2.7%) | 0.19, +0 (+0.0%) |
| 5 | 0.167 | 0.45, +4,200 (+9.4%) | 0.23, -1,100 (-2.5%) | 0.18, -1,800 (-4.1%) |
| 10 | 0.091 | 0.13, +2,400 (+4.7%) | 0.06, +200 (+0.4%) | 0.05, +100 (+0.2%) |
| 20 | 0.048 | 0.08, +7,000 (+12.4%) `*` | 0.03, -2,800 (-4.9%) | 0.04, +200 (+0.4%) |

##### MLP

| Ratio | Textbook thr | Uncalibrated | Platt (sigmoid) | Isotonic |
|---:|---:|---|---|---|
| 1 | 0.500 | 0.68, +4,700 (+22.7%) `*` | 0.42, +300 (+1.4%) | 0.37, +700 (+3.4%) |
| 2 | 0.333 | 0.48, +5,600 (+18.7%) `*` | 0.24, +600 (+2.0%) | 0.22, +400 (+1.3%) |
| 3 | 0.250 | 0.48, +7,100 (+20.9%) `*` | 0.24, +1,300 (+3.8%) | 0.22, +1,900 (+5.3%) |
| 5 | 0.167 | 0.48, +6,500 (+15.5%) `*` | 0.24, +1,100 (+2.6%) | 0.12, -900 (-2.0%) |
| 10 | 0.091 | 0.19, +2,500 (+4.9%) | 0.08, +100 (+0.2%) | 0.08, -300 (-0.6%) |
| 20 | 0.048 | 0.04, -3,000 (-4.5%) `*` | 0.03, +1,600 (+2.9%) | 0.01, -5,600 (-9.3%) |

##### XGBoost

| Ratio | Textbook thr | Uncalibrated | Platt (sigmoid) | Isotonic |
|---:|---:|---|---|---|
| 1 | 0.500 | 0.72, +5,800 (+27.5%) `*` | 0.49, +600 (+2.9%) `*` | 0.44, -100 (-0.5%) |
| 2 | 0.333 | 0.52, +5,500 (+18.0%) `*` | 0.29, -500 (-1.6%) | 0.41, -1,000 (-3.2%) |
| 3 | 0.250 | 0.52, +7,500 (+21.1%) `*` | 0.29, +1,200 (+3.4%) | 0.21, -100 (-0.3%) |
| 5 | 0.167 | 0.44, +3,600 (+8.0%) | 0.24, -2,900 (-6.4%) | 0.17, +0 (+0.0%) |
| 10 | 0.091 | 0.15, +2,800 (+5.3%) | 0.06, -400 (-0.7%) | 0.06, -1,800 (-3.3%) |
| 20 | 0.048 | 0.08, +11,500 (+20.5%) `*` | 0.03, +600 (+1.1%) | 0.05, -1,500 (-2.6%) |

#### Summary across ratios

| Model | Calibration | Ratios where textbook is within noise | Mean |gap| | Max |gap| | Mean |swept - textbook| thr |
|---|---|---|---:|---:|---:|
| Logistic Regression | Uncalibrated | 5, 10 (2/6) | 4,883 | 7,000 | 0.170 |
| Logistic Regression | Platt (sigmoid) | 1, 2, 3, 5, 10, 20 (6/6) | 867 | 2,800 | 0.026 |
| Logistic Regression | Isotonic | 1, 3, 5, 10, 20 (5/6) | 733 | 2,100 | 0.033 |
| MLP | Uncalibrated | 10 (1/6) | 4,900 | 7,100 | 0.163 |
| MLP | Platt (sigmoid) | 1, 2, 3, 5, 10, 20 (6/6) | 833 | 1,600 | 0.048 |
| MLP | Isotonic | 1, 2, 3, 5, 10, 20 (6/6) | 1,633 | 5,600 | 0.061 |
| XGBoost | Uncalibrated | 5, 10 (2/6) | 6,117 | 11,500 | 0.174 |
| XGBoost | Platt (sigmoid) | 2, 3, 5, 10, 20 (5/6) | 1,033 | 2,900 | 0.036 |
| XGBoost | Isotonic | 1, 2, 3, 5, 10, 20 (6/6) | 750 | 1,800 | 0.036 |

#### Saved calibrated probabilities

`artifacts/<model>_probs_calibrated.csv` has the same columns as `<model>_probs.csv` (split, y_true, proba). Because the file holds one probability per customer, it stores the calibrator with the lower **validation** Brier score; every method's numbers are in `artifacts/calibration.json`.

| Model | Saved method | Val Brier |
|---|---|---:|
| Logistic Regression | Platt (sigmoid) | 0.1377 |
| MLP | Platt (sigmoid) | 0.1420 |
| XGBoost | Isotonic | 0.1407 |

#### Conclusion

- Class weighting makes the raw probabilities badly miscalibrated: test ECE is Logistic Regression 0.150, MLP 0.140, XGBoost 0.147, and the mean predicted probability (0.41, 0.41, 0.41) is far above the 0.265 churn rate.
- Both calibrators fitted on out-of-fold training predictions fix most of this: best test ECE Logistic Regression 0.010 (Isotonic), MLP 0.027 (Platt (sigmoid)), XGBoost 0.016 (Isotonic). Brier scores fall accordingly. Ranking (ROC-AUC) is essentially unchanged: Platt is monotone, isotonic only adds ties.
- At the configured costs (C_FN=500, C_FP=100) the textbook threshold applied to *uncalibrated* probabilities changes test cost vs the swept threshold by Logistic Regression +4,200 (+9.4%), MLP +6,500 (+15.5%, significant), XGBoost +3,600 (+8.0%). After calibration the swept thresholds move down to 0.23, 0.18, 0.24, 0.12, 0.24, 0.17 (textbook 0.167) and the gaps are Logistic Regression Platt -1,100, Logistic Regression Isotonic -1,800, MLP Platt +1,100, MLP Isotonic -900, XGBoost Platt -2,900, XGBoost Isotonic +0. All calibrated gaps are within bootstrap noise.
- Across all ratios with Platt (sigmoid) calibration, the textbook threshold is within noise of the swept one in 17/18 (model, ratio) cases and costs the same or less in 7/18. Outside noise: XGBoost at ratio 1 (+600, textbook worse).
- Across all ratios with Isotonic calibration, the textbook threshold is within noise of the swept one in 17/18 (model, ratio) cases and costs the same or less in 12/18. Outside noise: Logistic Regression at ratio 2 (-2,100, textbook better).
- For comparison, on uncalibrated probabilities the textbook threshold is within noise in 5/18 cases, significantly worse in 12 and significantly better in 1. It is worse because it sits too low on inflated probabilities (too many offers).
- Practical reading: after calibration the threshold can be set directly from the cost ratio. When real costs arrive (stage 5) no re-sweep on validation is needed, and the threshold is no longer chasing noise in a validation set of about 280 churners: at the configured costs the swept calibrated thresholds range from 0.12 to 0.24 around the textbook 0.167. A non-significant gap is not proof of equality, because with about 280 test churners the confidence intervals are a few thousand wide.

## 7. Stage 5: Per-Customer (CLTV) Costs

### Stage 5 – Per-Customer Costs from CLTV

Generated by `src/churn/reporting/cltv_report.py` from the outputs of `cltv_data.py`, `decision_rules.py` (`--cost-mode cltv --c-offer 100 --accept-rate 0.3` and `--cost-mode flat --c-fn 500 --c-fp 100`) and `threshold_stability.py`. No model was retrained; the 34 model features are unchanged.

#### Cost model

> **Assumptions:** c_offer = **100** (cost of one retention offer) and accept_rate = **0.3** (probability that a contacted churner accepts and stays) are **assumptions, not measured values**. They are set with `--c-offer` and `--accept-rate`. CLTV is IBM's per-customer lifetime-value score.

| Outcome for customer i (value v_i = CLTV_i) | Cost |
|---|---|
| Missed churner (FN) | v_i |
| Contacted churner (TP) | c_offer + (1 - accept_rate) x v_i |
| Contacted non-churner (FP) | c_offer |
| Non-churner left alone (TN) | 0 |

Contacting customer i lowers expected cost exactly when p_i x accept_rate x v_i > c_offer, i.e. when **p_i > c_offer / (accept_rate x v_i)**: a personal threshold that is lower for valuable customers. With the defaults the personal thresholds on test range from 0.052 to 0.166 (median 0.074). The rule needs *calibrated* probabilities, so it uses `artifacts/<model>_probs_calibrated.csv` (see `calibration_report.md`).

Flat costs (C_FN, C_FP) are kept as the baseline: all flat results elsewhere in `results/` are unchanged.

#### Data: CLTV join

- `telco_ibm_33col.xlsx` joined to the cleaned data by customer ID: **7,043 of 7,043** matched (0 only in the project data, 0 only in the new file), **0 churn-label mismatches**.
- Only `CLTV` is used, as a cost input. Churn Score, Churn Reason, Churn Label/Value and the geography columns are not used as model inputs (Churn Score and Churn Reason leak the label). Churn Reason is saved to `artifacts/churn_reasons.csv` for checking SHAP explanations later.

| CLTV | n | Min | 25% | Median | Mean | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| All customers | 7,043 | 2,003 | 3,469 | 4,527 | 4,400 | 5,380 | 6,500 |
| Churners | 1,869 | 2,003 | 3,101 | 4,238 | 4,149 | 5,166 | 6,484 |
| Non-churners | 5,174 | 2,003 | 3,644 | 4,620 | 4,491 | 5,435 | 6,500 |
| Test churners | 280 | 2,010 | 2,930 | 4,045 | 4,043 | 5,104 | 6,295 |
| Test non-churners | 777 | 2,004 | 3,748 | 4,594 | 4,490 | 5,447 | 6,468 |

Churners have slightly *lower* CLTV than non-churners (median 4,238 vs 4,620). CLTV is high relative to the offer cost (minimum 2,003 vs c_offer 100), which is why the personal thresholds are low.

#### Decision rules on test (CLTV costs)

Rule (a) is the only rule with a tuned parameter (its threshold, swept on validation with per-customer costs, same grid and tie rule as before). Rule (b) has nothing to tune. Every rule is scored once on test. Net saving = cost of contacting nobody - cost of the rule. CLTV saved = accept_rate x CLTV of the contacted churners (expected value kept).

##### Logistic Regression

| Rule | Total cost | Net saving vs nobody | Recall | Contacted | CLTV saved |
|---|---:|---:|---:|---:|---:|
| (a) Global threshold, swept on val (t = 0.09) | 874,695 | 257,441 | 1.000 | 822 | 339,641 |
| (b) Per-customer Bayes, calibrated | 873,231 | 258,905 | 0.964 | 709 | 329,805 |
| (b) Per-customer Bayes, uncalibrated | 878,937 | 253,199 | 0.993 | 849 | 338,099 |
| (c) Top 10% by risk | 1,045,587 | 86,549 | 0.300 | 106 | 97,149 |
| (c) Top 20% by risk | 988,721 | 143,415 | 0.518 | 211 | 164,515 |
| (c) Top 30% by risk | 945,792 | 186,344 | 0.668 | 317 | 218,044 |
| (c) Contact everyone | 898,195 | 233,941 | 1.000 | 1,057 | 339,641 |
| (c) Contact nobody | 1,132,136 | 0 | 0.000 | 0 | 0 |

##### MLP

| Rule | Total cost | Net saving vs nobody | Recall | Contacted | CLTV saved |
|---|---:|---:|---:|---:|---:|
| (a) Global threshold, swept on val (t = 0.09) | 873,995 | 258,141 | 1.000 | 815 | 339,641 |
| (b) Per-customer Bayes, calibrated | 871,831 | 260,305 | 0.964 | 695 | 329,805 |
| (b) Per-customer Bayes, uncalibrated | 878,813 | 253,323 | 0.986 | 834 | 336,723 |
| (c) Top 10% by risk | 1,053,049 | 79,087 | 0.282 | 106 | 89,687 |
| (c) Top 20% by risk | 989,152 | 142,984 | 0.507 | 211 | 164,084 |
| (c) Top 30% by risk | 946,763 | 185,373 | 0.671 | 317 | 217,073 |
| (c) Contact everyone | 898,195 | 233,941 | 1.000 | 1,057 | 339,641 |
| (c) Contact nobody | 1,132,136 | 0 | 0.000 | 0 | 0 |

##### XGBoost

| Rule | Total cost | Net saving vs nobody | Recall | Contacted | CLTV saved |
|---|---:|---:|---:|---:|---:|
| (a) Global threshold, swept on val (t = 0.13) | 874,075 | 258,061 | 0.979 | 752 | 333,261 |
| (b) Per-customer Bayes, calibrated | 871,367 | 260,769 | 0.975 | 727 | 333,469 |
| (b) Per-customer Bayes, uncalibrated | 881,230 | 250,906 | 0.986 | 858 | 336,706 |
| (c) Top 10% by risk | 1,051,756 | 80,380 | 0.286 | 106 | 90,980 |
| (c) Top 20% by risk | 992,042 | 140,094 | 0.504 | 211 | 161,194 |
| (c) Top 30% by risk | 942,542 | 189,594 | 0.679 | 317 | 221,294 |
| (c) Contact everyone | 898,195 | 233,941 | 1.000 | 1,057 | 339,641 |
| (c) Contact nobody | 1,132,136 | 0 | 0.000 | 0 | 0 |

![Cost vs customers contacted](plots/cltv_cost_vs_contacted.png)

#### Is the per-customer rule better? (paired bootstrap on test)

5,000 resamples of the test customers (seed 42). Difference = cost of the first rule minus cost of the second (positive = the second rule is cheaper). Significant = the 95% CI excludes 0.

| Model | Comparison | Difference | 95% CI | Significant | Share of resamples where first is costlier |
|---|---|---:|---|---|---:|
| Logistic Regression | (a) global - (b) Bayes calibrated | +1,464 | [-5,164, +7,143] | no | 69.7% |
| Logistic Regression | (b) uncalibrated - (b) calibrated | +5,706 | [-764, +11,277] | no | 95.8% |
| MLP | (a) global - (b) Bayes calibrated | +2,164 | [-4,606, +7,969] | no | 76.4% |
| MLP | (b) uncalibrated - (b) calibrated | +6,982 | [+684, +12,187] | **yes** | 98.2% |
| XGBoost | (a) global - (b) Bayes calibrated | +2,708 | [-929, +7,252] | no | 92.1% |
| XGBoost | (b) uncalibrated - (b) calibrated | +9,863 | [+5,165, +13,566] | **yes** | 100.0% |

#### Model choice under CLTV costs (validation)

| Model | Val cost, rule (a) | Val cost, rule (b) calibrated | Test cost, rule (a) | Test cost, rule (b) calibrated |
|---|---:|---:|---:|---:|
| Logistic Regression | 916,422 | 917,331 | 874,695 | 873,231 |
| MLP | 918,565 | 920,482 | 873,995 | 871,831 |
| XGBoost | 913,654 | 915,321 | 874,075 | 871,367 |

Lowest validation cost: **XGBoost** under rule (a), **XGBoost** under rule (b). The spread between models is far smaller than the bootstrap noise above.

#### Same rules under flat costs (baseline)

Flat costs C_FN = 500, C_FP = 100. Rule (b) becomes the textbook threshold C_FP / (C_FP + C_FN) on calibrated probabilities. Rule (a) reproduces `cost_comparison.md` exactly (checked by `decision_rules.py`).

| Model | (a) cost (t) | (b) calibrated | (b) uncalibrated | (a) - (b cal) | 95% CI | Significant |
|---|---:|---:|---:|---:|---|---|
| Logistic Regression | 44,600 (0.45) | 43,500 | 48,800 | +1,100 | [-2,700, +5,100] | no |
| MLP | 42,000 (0.48) | 43,400 | 48,500 | -1,400 | [-5,000, +2,600] | no |
| XGBoost | 45,000 (0.44) | 43,800 | 48,600 | +1,200 | [-1,800, +4,600] | no |

#### Sensitivity to the assumptions

For each (accept_rate, c_offer) the rule-(a) threshold is re-swept on validation; both rules are scored on test. Gap = cost (a) - cost (b calibrated); `*` = 95% bootstrap CI excludes 0.

##### Logistic Regression

| accept_rate | c_offer = 50 | c_offer = 100 | c_offer = 200 |
|---:|---|---|---|
| 0.1 | (a) 1,057,835 / (b) 1,056,095: +1,739 | (a) 1,084,887 / (b) 1,083,571: +1,316 | (a) 1,120,419 / (b) 1,116,303: +4,116 |
| 0.2 | (a) 946,809 / (b) 946,242: +567 | (a) 983,533 / (b) 980,055: +3,479 | (a) 1,037,637 / (b) 1,035,006: +2,632 |
| 0.3 | (a) 834,645 / (b) 835,804: -1,159 | (a) 874,695 / (b) 873,231: +1,464 | (a) 941,788 / (b) 931,324: +10,464 |
| 0.5 | (a) 608,218 / (b) 611,948: -3,730 `*` | (a) 650,368 / (b) 649,831: +537 | (a) 723,632 / (b) 717,922: +5,710 |

##### MLP

| accept_rate | c_offer = 50 | c_offer = 100 | c_offer = 200 |
|---:|---|---|---|
| 0.1 | (a) 1,056,420 / (b) 1,056,610: -190 | (a) 1,081,876 / (b) 1,081,826: +50 | (a) 1,120,452 / (b) 1,116,593: +3,859 |
| 0.2 | (a) 946,459 / (b) 948,032: -1,573 | (a) 980,704 / (b) 981,085: -381 | (a) 1,031,616 / (b) 1,031,517: +99 |
| 0.3 | (a) 839,595 / (b) 836,247: +3,348 | (a) 873,995 / (b) 871,831: +2,164 | (a) 935,356 / (b) 935,589: -233 |
| 0.5 | (a) 613,168 / (b) 611,399: +1,769 | (a) 660,268 / (b) 651,660: +8,608 `*` | (a) 729,068 / (b) 720,150: +8,918 |

##### XGBoost

| accept_rate | c_offer = 50 | c_offer = 100 | c_offer = 200 |
|---:|---|---|---|
| 0.1 | (a) 1,058,187 / (b) 1,057,904: +283 | (a) 1,083,946 / (b) 1,082,868: +1,078 | (a) 1,121,002 / (b) 1,117,378: +3,624 |
| 0.2 | (a) 947,562 / (b) 947,373: +189 | (a) 984,237 / (b) 983,672: +565 | (a) 1,035,755 / (b) 1,033,599: +2,156 |
| 0.3 | (a) 834,495 / (b) 836,436: -1,941 | (a) 874,075 / (b) 871,367: +2,708 | (a) 941,793 / (b) 936,660: +5,134 |
| 0.5 | (a) 616,218 / (b) 611,528: +4,690 `*` | (a) 650,068 / (b) 653,254: -3,186 | (a) 725,590 / (b) 723,058: +2,532 |

Across 36 (model, accept_rate, c_offer) cases the Bayes rule is cheaper in 28; the gap is significant in 3: Logistic Regression at accept_rate 0.5, c_offer 50 (-3,730, global better); MLP at accept_rate 0.5, c_offer 100 (+8,608, Bayes better); XGBoost at accept_rate 0.5, c_offer 50 (+4,690, Bayes better).

#### EMPC (expected maximum profit for churn)

EMPC is from T. Verbraken, W. Verbeke and B. Baesens (2013), *A Novel Profit Maximizing Metric for Measuring Classification Performance of Customer Churn Prediction Models*, IEEE Transactions on Knowledge and Data Engineering 25(5), 961-973, doi:10.1109/TKDE.2012.50. (The task brief named the authors as Verbraken, Verdonck & Baesens; the TKDE paper by Verbraken, Verbeke & Baesens is the one that defines EMPC.) It is the expected profit per customer of a retention campaign that targets the best fraction of customers for each value of the acceptance probability gamma, averaged over gamma ~ Beta(alpha, beta). Profit at threshold t: CLV (gamma (1 - delta) - phi) pi0 F0(t) - CLV (delta + phi) pi1 F1(t), with delta = d/CLV, phi = f/CLV, pi0 = churn rate, and F0, F1 the fractions of churners and non-churners targeted. Implemented exactly in `src/churn/cost/empc.py` (upper envelope of the per-ROC-point profit lines, integrated with the Beta CDF). It depends only on the ranking, so uncalibrated scores are used. eta = expected fraction targeted.

- **Paper defaults:** CLV = 200, d = 10, f = 1, gamma ~ Beta(6, 14).
- **Project parameters:** CLV = mean CLTV of the split (test 4,371), d = 0, f = c_offer = 100, gamma ~ Beta(6, 14) (mean = accept_rate). This is the CLTV cost model above with one constant CLV for everyone.

| Model | EMPC val (paper) | EMPC test (paper) | eta test (paper) | EMPC val (project) | EMPC test (project) | eta test (project) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 10.104 | 10.558 | 0.530 | 270.10 | 274.61 | 0.647 |
| MLP | 10.073 | 10.561 | 0.483 | 267.10 | 273.36 | 0.681 |
| XGBoost | 10.038 | 10.512 | 0.508 | 270.68 | 272.30 | 0.665 |

Ranking by validation EMPC: paper defaults Logistic Regression > MLP > XGBoost; project parameters XGBoost > Logistic Regression > MLP. The flat-cost selection is Logistic Regression. The gap between the best and worst model is 0.066 per customer (0.7%) with the paper defaults and 3.58 (1.3%) with the project parameters, and the ranking flips between the two parameter sets.

#### Threshold stability (flat costs)

1,000 bootstrap resamples of the **validation** set (seed 42); the threshold is re-swept on each and scored on the fixed test set. The calibrated textbook threshold C_FP/(C_FP+C_FN) uses no validation data, so it has no spread. Threshold spreads of uncalibrated and calibrated probabilities are on different probability scales; the **test-cost spread** is the comparable number.

| C_FN / C_FP | Model | Method | Threshold (full val) | Threshold std | Threshold 5-95% | Test cost (full val) | Test cost mean | Test cost std | Test cost 5-95% |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| 5 | Logistic Regression | Uncalibrated, swept | 0.450 | 0.074 | 0.24-0.46 | 44,600 | 44,222 | 895 | 42,800-44,700 |
| 5 | Logistic Regression | Calibrated, swept | 0.230 | 0.045 | 0.10-0.23 | 44,600 | 44,269 | 1,174 | 42,300-46,300 |
| 5 | Logistic Regression | Calibrated, textbook | 0.167 | 0.000 | 0.17-0.17 | 43,500 | 43,500 | 0 | 43,500-43,500 |
| 5 | MLP | Uncalibrated, swept | 0.480 | 0.088 | 0.27-0.48 | 42,000 | 42,556 | 1,185 | 41,800-44,800 |
| 5 | MLP | Calibrated, swept | 0.240 | 0.052 | 0.12-0.24 | 42,300 | 42,838 | 1,132 | 42,200-44,300 |
| 5 | MLP | Calibrated, textbook | 0.167 | 0.000 | 0.17-0.17 | 43,400 | 43,400 | 0 | 43,400-43,400 |
| 5 | XGBoost | Uncalibrated, swept | 0.440 | 0.117 | 0.19-0.52 | 45,000 | 45,385 | 1,673 | 42,900-47,300 |
| 5 | XGBoost | Calibrated, swept | 0.170 | 0.053 | 0.09-0.28 | 43,800 | 45,398 | 1,569 | 43,800-47,500 |
| 5 | XGBoost | Calibrated, textbook | 0.167 | 0.000 | 0.17-0.17 | 43,800 | 43,800 | 0 | 43,800-43,800 |
| 2 | Logistic Regression | Uncalibrated, swept | 0.570 | 0.074 | 0.45-0.67 | 31,400 | 31,581 | 528 | 31,200-32,600 |
| 2 | Logistic Regression | Calibrated, swept | 0.320 | 0.066 | 0.23-0.43 | 31,500 | 31,633 | 563 | 30,900-32,600 |
| 2 | Logistic Regression | Calibrated, textbook | 0.333 | 0.000 | 0.33-0.33 | 31,400 | 31,400 | 0 | 31,400-31,400 |
| 2 | MLP | Uncalibrated, swept | 0.480 | 0.053 | 0.48-0.64 | 30,000 | 30,302 | 625 | 30,000-31,800 |
| 2 | MLP | Calibrated, swept | 0.240 | 0.052 | 0.24-0.38 | 30,600 | 30,808 | 457 | 30,400-31,600 |
| 2 | MLP | Calibrated, textbook | 0.333 | 0.000 | 0.33-0.33 | 31,200 | 31,200 | 0 | 31,200-31,200 |
| 2 | XGBoost | Uncalibrated, swept | 0.520 | 0.052 | 0.52-0.66 | 30,500 | 30,774 | 719 | 30,500-32,815 |
| 2 | XGBoost | Calibrated, swept | 0.410 | 0.086 | 0.21-0.44 | 31,200 | 31,794 | 955 | 30,200-33,500 |
| 2 | XGBoost | Calibrated, textbook | 0.333 | 0.000 | 0.33-0.33 | 30,200 | 30,200 | 0 | 30,200-30,200 |
| 10 | Logistic Regression | Uncalibrated, swept | 0.130 | 0.058 | 0.09-0.26 | 51,500 | 52,303 | 1,809 | 50,500-56,300 |
| 10 | Logistic Regression | Calibrated, swept | 0.060 | 0.025 | 0.03-0.12 | 50,900 | 51,601 | 1,929 | 50,900-57,300 |
| 10 | Logistic Regression | Calibrated, textbook | 0.091 | 0.000 | 0.09-0.09 | 51,100 | 51,100 | 0 | 51,100-51,100 |
| 10 | MLP | Uncalibrated, swept | 0.190 | 0.074 | 0.07-0.28 | 50,900 | 53,148 | 2,342 | 50,900-56,800 |
| 10 | MLP | Calibrated, swept | 0.080 | 0.035 | 0.03-0.12 | 51,700 | 53,573 | 1,869 | 51,700-55,400 |
| 10 | MLP | Calibrated, textbook | 0.091 | 0.000 | 0.09-0.09 | 51,800 | 51,800 | 0 | 51,800-51,800 |
| 10 | XGBoost | Uncalibrated, swept | 0.150 | 0.032 | 0.13-0.20 | 53,300 | 53,145 | 939 | 51,800-53,800 |
| 10 | XGBoost | Calibrated, swept | 0.060 | 0.023 | 0.05-0.11 | 53,800 | 53,129 | 973 | 52,000-53,800 |
| 10 | XGBoost | Calibrated, textbook | 0.091 | 0.000 | 0.09-0.09 | 52,000 | 52,000 | 0 | 52,000-52,000 |

![Threshold stability](plots/threshold_stability.png)

#### Conclusions

- **The per-customer Bayes rule (calibrated) is the cheapest rule for every model on test.** It beats the global threshold by Logistic Regression +1,464, MLP +2,164, XGBoost +2,708, but **none of these differences is significant** (all 95% CIs include 0). The Bayes rule is cheaper in 70%, 76%, 92% of resamples. Its practical advantage is that it needs no validation sweep and adapts to new costs or CLTVs immediately.
- **Calibration is what makes the Bayes rule work**: on uncalibrated probabilities it contacts more customers and costs Logistic Regression +5,706 (not significant), MLP +6,982 (significant), XGBoost +9,863 (significant) more than on calibrated ones.
- **Under these assumptions almost everyone is worth contacting.** CLTV (median 4,527) dwarfs the 100 offer, so the personal thresholds are 0.05-0.17 and the best rules contact 695-822 of 1,057 test customers. Contacting everyone is only 24,964 worse than the LR Bayes rule, while fixed top-k% campaigns (10-30%) leave most of the saving on the table. The conclusion depends heavily on accept_rate and c_offer, which are assumptions: see the sensitivity tables.
- **EMPC does not separate the models** (best-worst gap 0.7% with the paper defaults, 1.3% with the project parameters); the top model by validation EMPC is Logistic Regression (paper parameters) and XGBoost (project parameters), vs Logistic Regression under flat costs, but with differences this small the choice of model does not change materially.
- **Threshold stability**: re-sweeping on resampled validation sets moves the threshold a lot (e.g. Logistic Regression uncalibrated std 0.074, MLP uncalibrated std 0.088, XGBoost uncalibrated std 0.117 at ratio 5) and with it the test cost. The calibrated textbook threshold has no such spread and its test cost is at or below the mean swept test cost in 14/18 (model, ratio, method) comparisons.
- Flat costs remain the documented baseline; their results are unchanged.

## 8. Cost Regimes and Fixed-Budget Targeting

### Cost Regimes and Fixed-Budget Targeting

Generated by `src/churn/reporting/budget_report.py` from `artifacts/budget_targeting.json` (`src/churn/cost/budget_targeting.py`). Per-customer CLTV cost model (see `cltv_cost_report.md`); no model was retrained, thresholds come from validation only, and test is scored once per setting.

#### Cost settings

> **Assumptions:** c_offer and accept_rate are assumptions, not measured values. Here c_offer is expressed as a fraction of the mean **training-set** CLTV (4,404.85): c_offer = offer_frac x 4,404.85 (`--offer-frac`). The pipeline flags for this run gave c_offer from --c-offer 100 and accept_rate = 0.3.

| offer_frac | c_offer |
|---:|---:|
| 0.05 | 220.24 |
| 0.1 | 440.48 |
| 0.2 | 880.97 |
| 0.3 | 1,321.45 |

A useful summary of a setting is the break-even churn probability of an average customer, c_offer / (accept_rate x mean CLTV) = offer_frac / accept_rate: below it, contacting does not pay.

#### 1. Where do per-customer costs make a difference?

For every (offer_frac, accept_rate) cell, rule (a) sweeps one threshold on validation with per-customer costs, rule (b) contacts customer i when p_i > c_offer / (accept_rate x CLTV_i). Both are scored once on test. Difference = cost (a) - cost (b calibrated), paired bootstrap with 5,000 resamples (seed 42); positive = the per-customer rule is cheaper. `*` = 95% CI excludes 0.

![Logistic Regression cost-regime heatmap](plots/cost_regime_heatmap_logistic_regression.png)

![MLP cost-regime heatmap](plots/cost_regime_heatmap_mlp.png)

![XGBoost cost-regime heatmap](plots/cost_regime_heatmap_xgboost.png)

##### Logistic Regression

| offer_frac | accept_rate | Break-even p | Rule | Contacted | Total cost | Saving vs nobody | Saving vs everyone | (a) - (b cal) [95% CI] |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0.05 | 0.1 | 0.50 | (a) global threshold | 169 | 1,123,840 | 8,296 | 127,879 |  |
| 0.05 | 0.1 | 0.50 | (b) Bayes, calibrated | 168 | 1,119,366 | 12,770 | 132,353 | +4,474 [-229, +9,212] |
| 0.05 | 0.1 | 0.50 | (b) Bayes, uncalibrated | 359 | 1,130,063 | 2,073 | 121,656 |  |
| 0.05 | 0.2 | 0.25 | (a) global threshold | 486 | 1,047,475 | 84,661 | 91,030 |  |
| 0.05 | 0.2 | 0.25 | (b) Bayes, calibrated | 433 | 1,044,270 | 87,866 | 94,235 | +3,205 [-2,250, +8,994] |
| 0.05 | 0.2 | 0.25 | (b) Bayes, uncalibrated | 629 | 1,056,213 | 75,923 | 82,291 |  |
| 0.05 | 0.3 | 0.17 | (a) global threshold | 486 | 951,626 | 180,510 | 73,665 |  |
| 0.05 | 0.3 | 0.17 | (b) Bayes, calibrated | 552 | 943,021 | 189,115 | 82,270 | +8,605 [-2,270, +20,135] |
| 0.05 | 0.3 | 0.17 | (b) Bayes, uncalibrated | 720 | 959,522 | 172,614 | 65,769 |  |
| 0.05 | 0.5 | 0.10 | (a) global threshold | 748 | 738,371 | 393,765 | 60,493 |  |
| 0.05 | 0.5 | 0.10 | (b) Bayes, calibrated | 660 | 734,546 | 397,590 | 64,318 | +3,825 [-7,442, +13,311] |
| 0.05 | 0.5 | 0.10 | (b) Bayes, uncalibrated | 804 | 746,825 | 385,311 | 52,039 |  |
| 0.1 | 0.1 | 1.00 | (a) global threshold | 2 | 1,131,841 | 295 | 352,673 |  |
| 0.1 | 0.1 | 1.00 | (b) Bayes, calibrated | 7 | 1,131,778 | 358 | 352,737 | +64 [-1,066, +942] |
| 0.1 | 0.1 | 1.00 | (b) Bayes, uncalibrated | 38 | 1,134,019 | -1,883 | 350,496 |  |
| 0.1 | 0.2 | 0.50 | (a) global threshold | 169 | 1,115,543 | 16,593 | 255,758 |  |
| 0.1 | 0.2 | 0.50 | (b) Bayes, calibrated | 168 | 1,106,596 | 25,540 | 264,705 | +8,947 [-458, +18,423] |
| 0.1 | 0.2 | 0.50 | (b) Bayes, uncalibrated | 359 | 1,127,990 | 4,146 | 243,311 |  |
| 0.1 | 0.3 | 0.33 | (a) global threshold | 323 | 1,054,168 | 77,968 | 203,920 |  |
| 0.1 | 0.3 | 0.33 | (b) Bayes, calibrated | 327 | 1,042,276 | 89,860 | 215,812 | +11,892 [-1,523, +25,925] |
| 0.1 | 0.3 | 0.33 | (b) Bayes, uncalibrated | 554 | 1,067,997 | 64,139 | 190,091 |  |
| 0.1 | 0.5 | 0.20 | (a) global threshold | 486 | 866,965 | 265,171 | 164,695 |  |
| 0.1 | 0.5 | 0.20 | (b) Bayes, calibrated | 503 | 860,209 | 271,927 | 171,451 | +6,756 [-8,432, +23,141] |
| 0.1 | 0.5 | 0.20 | (b) Bayes, uncalibrated | 680 | 883,652 | 248,484 | 148,009 |  |
| 0.2 | 0.1 | 2.00 | (a) global threshold | 2 | 1,132,722 | -586 | 817,385 |  |
| 0.2 | 0.1 | 2.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 817,971 | +586 [+0, +1,474] |
| 0.2 | 0.1 | 2.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 817,971 |  |
| 0.2 | 0.2 | 1.00 | (a) global threshold | 2 | 1,131,547 | 589 | 705,347 |  |
| 0.2 | 0.2 | 1.00 | (b) Bayes, calibrated | 7 | 1,131,419 | 717 | 705,474 | +127 [-2,132, +1,885] |
| 0.2 | 0.2 | 1.00 | (b) Bayes, uncalibrated | 38 | 1,135,902 | -3,766 | 700,991 |  |
| 0.2 | 0.3 | 0.67 | (a) global threshold | 69 | 1,127,296 | 4,840 | 596,383 |  |
| 0.2 | 0.3 | 0.67 | (b) Bayes, calibrated | 73 | 1,118,222 | 13,914 | 605,457 | +9,074 [-2,046, +19,769] |
| 0.2 | 0.3 | 0.67 | (b) Bayes, uncalibrated | 223 | 1,148,412 | -16,276 | 575,267 |  |
| 0.2 | 0.5 | 0.40 | (a) global threshold | 228 | 1,040,053 | 92,083 | 457,199 |  |
| 0.2 | 0.5 | 0.40 | (b) Bayes, calibrated | 256 | 1,024,804 | 107,332 | 472,448 | +15,249 [-8,932, +39,886] |
| 0.2 | 0.5 | 0.40 | (b) Bayes, uncalibrated | 469 | 1,072,387 | 59,749 | 424,866 |  |
| 0.3 | 0.1 | 3.00 | (a) global threshold | 2 | 1,133,603 | -1,467 | 1,282,096 |  |
| 0.3 | 0.1 | 3.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,283,563 | +1,467 [+0, +3,676] |
| 0.3 | 0.1 | 3.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,283,563 |  |
| 0.3 | 0.2 | 1.50 | (a) global threshold | 2 | 1,132,428 | -292 | 1,170,058 |  |
| 0.3 | 0.2 | 1.50 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,170,349 | +292 [+0, +745] |
| 0.3 | 0.2 | 1.50 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,170,349 |  |
| 0.3 | 0.3 | 1.00 | (a) global threshold | 2 | 1,131,252 | 884 | 1,058,020 |  |
| 0.3 | 0.3 | 1.00 | (b) Bayes, calibrated | 7 | 1,131,061 | 1,075 | 1,058,211 | +191 [-3,199, +2,827] |
| 0.3 | 0.3 | 1.00 | (b) Bayes, uncalibrated | 38 | 1,137,785 | -5,649 | 1,051,487 |  |
| 0.3 | 0.5 | 0.60 | (a) global threshold | 169 | 1,127,875 | 4,261 | 834,969 |  |
| 0.3 | 0.5 | 0.60 | (b) Bayes, calibrated | 104 | 1,087,666 | 44,470 | 875,179 | +40,209 [+21,341, +59,152] `*` |
| 0.3 | 0.5 | 0.60 | (b) Bayes, uncalibrated | 262 | 1,152,431 | -20,295 | 810,414 |  |

##### MLP

| offer_frac | accept_rate | Break-even p | Rule | Contacted | Total cost | Saving vs nobody | Saving vs everyone | (a) - (b cal) [95% CI] |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0.05 | 0.1 | 0.50 | (a) global threshold | 205 | 1,124,602 | 7,534 | 127,117 |  |
| 0.05 | 0.1 | 0.50 | (b) Bayes, calibrated | 142 | 1,119,886 | 12,250 | 131,833 | +4,716 [+1,176, +8,222] `*` |
| 0.05 | 0.1 | 0.50 | (b) Bayes, uncalibrated | 351 | 1,129,384 | 2,752 | 122,334 |  |
| 0.05 | 0.2 | 0.25 | (a) global threshold | 460 | 1,040,927 | 91,209 | 97,577 |  |
| 0.05 | 0.2 | 0.25 | (b) Bayes, calibrated | 411 | 1,041,311 | 90,825 | 97,194 | -383 [-6,067, +5,367] |
| 0.05 | 0.2 | 0.25 | (b) Bayes, uncalibrated | 624 | 1,055,322 | 76,814 | 83,183 |  |
| 0.05 | 0.3 | 0.17 | (a) global threshold | 460 | 944,667 | 187,469 | 80,624 |  |
| 0.05 | 0.3 | 0.17 | (b) Bayes, calibrated | 531 | 947,257 | 184,879 | 78,034 | -2,590 [-11,391, +7,247] |
| 0.05 | 0.3 | 0.17 | (b) Bayes, uncalibrated | 707 | 958,042 | 174,094 | 67,249 |  |
| 0.05 | 0.5 | 0.10 | (a) global threshold | 690 | 733,023 | 399,113 | 65,841 |  |
| 0.05 | 0.5 | 0.10 | (b) Bayes, calibrated | 638 | 731,810 | 400,326 | 67,055 | +1,214 [-8,018, +8,938] |
| 0.05 | 0.5 | 0.10 | (b) Bayes, uncalibrated | 796 | 747,383 | 384,753 | 51,481 |  |
| 0.1 | 0.1 | 1.00 | (a) global threshold | 0 | 1,132,136 | 0 | 352,379 |  |
| 0.1 | 0.1 | 1.00 | (b) Bayes, calibrated | 10 | 1,131,416 | 720 | 353,098 | +720 [-522, +1,815] |
| 0.1 | 0.1 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,134,818 | -2,682 | 349,697 |  |
| 0.1 | 0.2 | 0.50 | (a) global threshold | 205 | 1,117,068 | 15,068 | 254,233 |  |
| 0.1 | 0.2 | 0.50 | (b) Bayes, calibrated | 142 | 1,107,636 | 24,500 | 263,665 | +9,432 [+2,353, +16,444] `*` |
| 0.1 | 0.2 | 0.50 | (b) Bayes, uncalibrated | 351 | 1,126,632 | 5,504 | 244,668 |  |
| 0.1 | 0.3 | 0.33 | (a) global threshold | 460 | 1,045,979 | 86,157 | 212,108 |  |
| 0.1 | 0.3 | 0.33 | (b) Bayes, calibrated | 297 | 1,038,201 | 93,935 | 219,887 | +7,778 [-5,371, +20,367] |
| 0.1 | 0.3 | 0.33 | (b) Bayes, uncalibrated | 541 | 1,068,242 | 63,894 | 189,845 |  |
| 0.1 | 0.5 | 0.20 | (a) global threshold | 460 | 853,459 | 278,677 | 178,201 |  |
| 0.1 | 0.5 | 0.20 | (b) Bayes, calibrated | 486 | 856,186 | 275,950 | 175,474 | -2,727 [-16,647, +12,301] |
| 0.1 | 0.5 | 0.20 | (b) Bayes, uncalibrated | 677 | 882,586 | 249,550 | 149,075 |  |
| 0.2 | 0.1 | 2.00 | (a) global threshold | 0 | 1,132,136 | 0 | 817,971 |  |
| 0.2 | 0.1 | 2.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 817,971 | +0 [+0, +0] |
| 0.2 | 0.1 | 2.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 817,971 |  |
| 0.2 | 0.2 | 1.00 | (a) global threshold | 0 | 1,132,136 | 0 | 704,757 |  |
| 0.2 | 0.2 | 1.00 | (b) Bayes, calibrated | 10 | 1,130,697 | 1,439 | 706,196 | +1,439 [-1,045, +3,630] |
| 0.2 | 0.2 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,137,500 | -5,364 | 699,394 |  |
| 0.2 | 0.3 | 0.67 | (a) global threshold | 36 | 1,127,985 | 4,151 | 595,695 |  |
| 0.2 | 0.3 | 0.67 | (b) Bayes, calibrated | 58 | 1,120,017 | 12,119 | 603,663 | +7,968 [-1,811, +17,444] |
| 0.2 | 0.3 | 0.67 | (b) Bayes, uncalibrated | 202 | 1,140,070 | -7,934 | 583,610 |  |
| 0.2 | 0.5 | 0.40 | (a) global threshold | 261 | 1,042,675 | 89,461 | 454,577 |  |
| 0.2 | 0.5 | 0.40 | (b) Bayes, calibrated | 220 | 1,030,924 | 101,212 | 466,328 | +11,751 [-9,033, +32,910] |
| 0.2 | 0.5 | 0.40 | (b) Bayes, uncalibrated | 461 | 1,067,442 | 64,694 | 429,810 |  |
| 0.3 | 0.1 | 3.00 | (a) global threshold | 0 | 1,132,136 | 0 | 1,283,563 |  |
| 0.3 | 0.1 | 3.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,283,563 | +0 [+0, +0] |
| 0.3 | 0.1 | 3.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,283,563 |  |
| 0.3 | 0.2 | 1.50 | (a) global threshold | 0 | 1,132,136 | 0 | 1,170,349 |  |
| 0.3 | 0.2 | 1.50 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,170,349 | +0 [+0, +0] |
| 0.3 | 0.2 | 1.50 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,170,349 |  |
| 0.3 | 0.3 | 1.00 | (a) global threshold | 0 | 1,132,136 | 0 | 1,057,136 |  |
| 0.3 | 0.3 | 1.00 | (b) Bayes, calibrated | 10 | 1,129,977 | 2,159 | 1,059,294 | +2,159 [-1,567, +5,445] |
| 0.3 | 0.3 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,140,181 | -8,045 | 1,049,090 |  |
| 0.3 | 0.5 | 0.60 | (a) global threshold | 105 | 1,122,827 | 9,309 | 840,018 |  |
| 0.3 | 0.5 | 0.60 | (b) Bayes, calibrated | 78 | 1,097,230 | 34,906 | 865,615 | +25,597 [+8,384, +42,806] `*` |
| 0.3 | 0.5 | 0.60 | (b) Bayes, uncalibrated | 258 | 1,140,389 | -8,253 | 822,455 |  |

##### XGBoost

| offer_frac | accept_rate | Break-even p | Rule | Contacted | Total cost | Saving vs nobody | Saving vs everyone | (a) - (b cal) [95% CI] |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 0.05 | 0.1 | 0.50 | (a) global threshold | 231 | 1,125,678 | 6,458 | 126,041 |  |
| 0.05 | 0.1 | 0.50 | (b) Bayes, calibrated | 165 | 1,119,809 | 12,327 | 131,909 | +5,869 [+2,052, +9,683] `*` |
| 0.05 | 0.1 | 0.50 | (b) Bayes, uncalibrated | 347 | 1,128,977 | 3,159 | 122,741 |  |
| 0.05 | 0.2 | 0.25 | (a) global threshold | 432 | 1,044,500 | 87,636 | 94,005 |  |
| 0.05 | 0.2 | 0.25 | (b) Bayes, calibrated | 428 | 1,044,816 | 87,320 | 93,688 | -317 [-6,505, +6,130] |
| 0.05 | 0.2 | 0.25 | (b) Bayes, uncalibrated | 636 | 1,057,960 | 74,176 | 80,545 |  |
| 0.05 | 0.3 | 0.17 | (a) global threshold | 699 | 955,943 | 176,193 | 69,348 |  |
| 0.05 | 0.3 | 0.17 | (b) Bayes, calibrated | 568 | 951,910 | 180,226 | 73,382 | +4,033 [-6,643, +13,681] |
| 0.05 | 0.3 | 0.17 | (b) Bayes, uncalibrated | 719 | 957,021 | 175,115 | 68,270 |  |
| 0.05 | 0.5 | 0.10 | (a) global threshold | 736 | 740,488 | 391,648 | 58,376 |  |
| 0.05 | 0.5 | 0.10 | (b) Bayes, calibrated | 682 | 737,074 | 395,062 | 61,790 | +3,414 [-4,374, +10,092] |
| 0.05 | 0.5 | 0.10 | (b) Bayes, uncalibrated | 801 | 748,485 | 383,651 | 50,380 |  |
| 0.1 | 0.1 | 1.00 | (a) global threshold | 3 | 1,132,017 | 119 | 352,498 |  |
| 0.1 | 0.1 | 1.00 | (b) Bayes, calibrated | 10 | 1,132,660 | -524 | 351,855 | -643 [-2,418, +792] |
| 0.1 | 0.1 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,134,760 | -2,624 | 349,754 |  |
| 0.1 | 0.2 | 0.50 | (a) global threshold | 231 | 1,119,220 | 12,916 | 252,081 |  |
| 0.1 | 0.2 | 0.50 | (b) Bayes, calibrated | 165 | 1,107,483 | 24,653 | 263,818 | +11,737 [+4,104, +19,366] `*` |
| 0.1 | 0.2 | 0.50 | (b) Bayes, uncalibrated | 347 | 1,125,818 | 6,318 | 245,483 |  |
| 0.1 | 0.3 | 0.33 | (a) global threshold | 432 | 1,048,254 | 83,882 | 209,834 |  |
| 0.1 | 0.3 | 0.33 | (b) Bayes, calibrated | 324 | 1,036,672 | 95,464 | 221,415 | +11,582 [+1,048, +22,145] `*` |
| 0.1 | 0.3 | 0.33 | (b) Bayes, uncalibrated | 552 | 1,069,632 | 62,504 | 188,455 |  |
| 0.1 | 0.5 | 0.20 | (a) global threshold | 488 | 869,280 | 262,856 | 162,380 |  |
| 0.1 | 0.5 | 0.20 | (b) Bayes, calibrated | 495 | 858,736 | 273,400 | 172,924 | +10,544 [-4,016, +26,173] |
| 0.1 | 0.5 | 0.20 | (b) Bayes, uncalibrated | 684 | 890,076 | 242,060 | 141,584 |  |
| 0.2 | 0.1 | 2.00 | (a) global threshold | 3 | 1,133,338 | -1,202 | 816,769 |  |
| 0.2 | 0.1 | 2.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 817,971 | +1,202 [+0, +2,765] |
| 0.2 | 0.1 | 2.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 817,971 |  |
| 0.2 | 0.2 | 1.00 | (a) global threshold | 3 | 1,131,898 | 238 | 704,996 |  |
| 0.2 | 0.2 | 1.00 | (b) Bayes, calibrated | 10 | 1,133,183 | -1,047 | 703,710 | -1,286 [-4,836, +1,583] |
| 0.2 | 0.2 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,137,385 | -5,249 | 699,508 |  |
| 0.2 | 0.3 | 0.67 | (a) global threshold | 83 | 1,131,828 | 308 | 591,851 |  |
| 0.2 | 0.3 | 0.67 | (b) Bayes, calibrated | 75 | 1,117,252 | 14,884 | 606,428 | +14,577 [+3,701, +25,616] `*` |
| 0.2 | 0.3 | 0.67 | (b) Bayes, uncalibrated | 215 | 1,141,391 | -9,255 | 582,289 |  |
| 0.2 | 0.5 | 0.40 | (a) global threshold | 231 | 1,048,969 | 83,167 | 448,283 |  |
| 0.2 | 0.5 | 0.40 | (b) Bayes, calibrated | 254 | 1,023,639 | 108,497 | 473,614 | +25,331 [+821, +51,112] `*` |
| 0.2 | 0.5 | 0.40 | (b) Bayes, uncalibrated | 473 | 1,076,845 | 55,291 | 420,407 |  |
| 0.3 | 0.1 | 3.00 | (a) global threshold | 3 | 1,134,660 | -2,524 | 1,281,039 |  |
| 0.3 | 0.1 | 3.00 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,283,563 | +2,524 [+0, +5,789] |
| 0.3 | 0.1 | 3.00 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,283,563 |  |
| 0.3 | 0.2 | 1.50 | (a) global threshold | 3 | 1,133,219 | -1,083 | 1,169,266 |  |
| 0.3 | 0.2 | 1.50 | (b) Bayes, calibrated | 0 | 1,132,136 | 0 | 1,170,349 | +1,083 [+0, +2,924] |
| 0.3 | 0.2 | 1.50 | (b) Bayes, uncalibrated | 0 | 1,132,136 | 0 | 1,170,349 |  |
| 0.3 | 0.3 | 1.00 | (a) global threshold | 3 | 1,131,778 | 358 | 1,057,493 |  |
| 0.3 | 0.3 | 1.00 | (b) Bayes, calibrated | 10 | 1,133,707 | -1,571 | 1,055,565 | -1,929 [-7,253, +2,375] |
| 0.3 | 0.3 | 1.00 | (b) Bayes, uncalibrated | 35 | 1,140,009 | -7,873 | 1,049,262 |  |
| 0.3 | 0.5 | 0.60 | (a) global threshold | 83 | 1,119,436 | 12,700 | 843,408 |  |
| 0.3 | 0.5 | 0.60 | (b) Bayes, calibrated | 104 | 1,099,593 | 32,543 | 863,251 | +19,843 [-1,567, +41,831] |
| 0.3 | 0.5 | 0.60 | (b) Bayes, uncalibrated | 260 | 1,146,306 | -14,170 | 816,539 |  |

##### Summary

| Model | Significant cells | Cells (offer_frac, accept_rate: difference) | Significant cells where (a) is cheaper |
|---|---:|---|---:|
| Logistic Regression | 1 / 16 | (0.3, 0.5): +40,209 | 0 |
| MLP | 3 / 16 | (0.05, 0.1): +4,716; (0.1, 0.2): +9,432; (0.3, 0.5): +25,597 | 0 |
| XGBoost | 5 / 16 | (0.05, 0.1): +5,869; (0.1, 0.2): +11,737; (0.1, 0.3): +11,582; (0.2, 0.3): +14,577; (0.2, 0.5): +25,331 | 0 |

Every significant cell has break-even probability offer_frac / accept_rate between 0.33 and 0.67, and there the calibrated Bayes rule contacts 75-324 of 1,057 test customers: the selective regime, where only part of the base is worth an offer. When the break-even probability is low, nearly everyone is worth contacting; when it is near or above 1, almost nobody is. In both cases the two rules make almost the same decisions.

#### 2. Fixed-budget targeting

The campaign can contact exactly K% of the test customers. Two ways to choose them, both on calibrated probabilities: (i) highest churn probability p; (ii) highest expected profit p x accept_rate x CLTV - c_offer. Profit = cost of contacting nobody - cost of the campaign. CLTV saved = accept_rate x CLTV of the churners reached.

Bootstrap: in every resample each ranking again contacts exactly K% of the resampled customers, so both campaigns always send the same number of offers. With equal offer counts **c_offer cancels from the difference** (ii) - (i), which depends only on accept_rate and the CLTV of the churners each ranking reaches. That is why the difference and its CI are the same in every setting below that shares accept_rate; c_offer only shifts both profits down.

##### Logistic Regression

![Logistic Regression budget targeting](plots/budget_targeting_logistic_regression.png)

**Flags (--c-offer 100)**: c_offer 100.00, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 47,049 | 50,300 | 45 / 36 | 52,349 / 55,600 | +3,251 [-4,831, +14,444] |
| 10% | 106 | 86,549 | 99,954 | 84 / 75 | 97,149 / 110,554 | +13,405 [+3,210, +28,729] `*` |
| 15% | 159 | 109,068 | 128,934 | 111 / 100 | 124,968 / 144,834 | +19,866 [+2,910, +33,280] `*` |
| 20% | 211 | 143,415 | 152,955 | 145 / 125 | 164,515 / 174,055 | +9,540 [-4,601, +24,472] |
| 30% | 317 | 186,344 | 198,171 | 187 / 177 | 218,044 / 229,871 | +11,828 [-4,442, +24,737] |

**offer_frac 0.1**: c_offer 440.48, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 29,004 | 32,255 | 45 / 36 | 52,349 / 55,600 | +3,251 [-4,831, +14,444] |
| 10% | 106 | 50,458 | 63,863 | 84 / 75 | 97,149 / 110,554 | +13,405 [+3,210, +28,729] `*` |
| 15% | 159 | 54,931 | 74,797 | 111 / 100 | 124,968 / 144,834 | +19,866 [+2,910, +33,280] `*` |
| 20% | 211 | 71,573 | 81,113 | 145 / 125 | 164,515 / 174,055 | +9,540 [-4,601, +24,472] |
| 30% | 317 | 78,410 | 90,238 | 187 / 177 | 218,044 / 229,871 | +11,828 [-4,442, +24,737] |

**offer_frac 0.2**: c_offer 880.97, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 5,658 | 8,909 | 45 / 36 | 52,349 / 55,600 | +3,251 [-4,831, +14,444] |
| 10% | 106 | 3,766 | 17,171 | 84 / 75 | 97,149 / 110,554 | +13,405 [+3,210, +28,729] `*` |
| 15% | 159 | -15,106 | 4,760 | 111 / 100 | 124,968 / 144,834 | +19,866 [+2,910, +33,280] `*` |
| 20% | 211 | -21,370 | -11,830 | 145 / 125 | 164,515 / 174,055 | +9,540 [-4,601, +24,472] |
| 30% | 317 | -61,224 | -49,396 | 187 / 177 | 218,044 / 229,871 | +11,828 [-4,442, +24,737] |

##### MLP

![MLP budget targeting](plots/budget_targeting_mlp.png)

**Flags (--c-offer 100)**: c_offer 100.00, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 47,105 | 51,671 | 45 / 37 | 52,405 / 56,971 | +4,566 [-3,785, +14,829] |
| 10% | 106 | 79,087 | 94,340 | 79 / 71 | 89,687 / 104,940 | +15,253 [+2,513, +27,592] `*` |
| 15% | 159 | 112,765 | 128,138 | 112 / 102 | 128,665 / 144,038 | +15,373 [+2,214, +28,346] `*` |
| 20% | 211 | 142,984 | 147,620 | 142 / 124 | 164,084 / 168,720 | +4,636 [-5,678, +20,827] |
| 30% | 317 | 185,373 | 202,070 | 188 / 180 | 217,073 / 233,770 | +16,698 [+2,097, +32,799] `*` |

**offer_frac 0.1**: c_offer 440.48, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 29,060 | 33,626 | 45 / 37 | 52,405 / 56,971 | +4,566 [-3,785, +14,829] |
| 10% | 106 | 42,995 | 58,248 | 79 / 71 | 89,687 / 104,940 | +15,253 [+2,513, +27,592] `*` |
| 15% | 159 | 58,628 | 74,001 | 112 / 102 | 128,665 / 144,038 | +15,373 [+2,214, +28,346] `*` |
| 20% | 211 | 71,141 | 75,778 | 142 / 124 | 164,084 / 168,720 | +4,636 [-5,678, +20,827] |
| 30% | 317 | 77,439 | 94,137 | 188 / 180 | 217,073 / 233,770 | +16,698 [+2,097, +32,799] `*` |

**offer_frac 0.2**: c_offer 880.97, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 5,714 | 10,280 | 45 / 37 | 52,405 / 56,971 | +4,566 [-3,785, +14,829] |
| 10% | 106 | -3,696 | 11,557 | 79 / 71 | 89,687 / 104,940 | +15,253 [+2,513, +27,592] `*` |
| 15% | 159 | -11,409 | 3,964 | 112 / 102 | 128,665 / 144,038 | +15,373 [+2,214, +28,346] `*` |
| 20% | 211 | -21,801 | -17,164 | 142 / 124 | 164,084 / 168,720 | +4,636 [-5,678, +20,827] |
| 30% | 317 | -62,194 | -45,497 | 188 / 180 | 217,073 / 233,770 | +16,698 [+2,097, +32,799] `*` |

##### XGBoost

![XGBoost budget targeting](plots/budget_targeting_xgboost.png)

**Flags (--c-offer 100)**: c_offer 100.00, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 45,598 | 50,216 | 45 / 36 | 50,898 / 55,516 | +4,619 [-2,803, +16,326] |
| 10% | 106 | 77,156 | 92,267 | 80 / 71 | 87,756 / 102,867 | +15,111 [+2,265, +30,777] `*` |
| 15% | 159 | 109,668 | 124,699 | 110 / 100 | 125,568 / 140,599 | +15,031 [+226, +27,477] `*` |
| 20% | 211 | 140,094 | 153,226 | 141 / 128 | 161,194 / 174,326 | +13,132 [-1,217, +25,867] |
| 30% | 317 | 191,062 | 201,933 | 192 / 178 | 222,762 / 233,633 | +10,871 [-2,370, +26,284] |

**offer_frac 0.1**: c_offer 440.48, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 27,552 | 32,171 | 45 / 36 | 50,898 / 55,516 | +4,619 [-2,803, +16,326] |
| 10% | 106 | 41,065 | 56,176 | 80 / 71 | 87,756 / 102,867 | +15,111 [+2,265, +30,777] `*` |
| 15% | 159 | 55,531 | 70,562 | 110 / 100 | 125,568 / 140,599 | +15,031 [+226, +27,477] `*` |
| 20% | 211 | 68,252 | 81,383 | 141 / 128 | 161,194 / 174,326 | +13,132 [-1,217, +25,867] |
| 30% | 317 | 83,129 | 94,000 | 192 / 178 | 222,762 / 233,633 | +10,871 [-2,370, +26,284] |

**offer_frac 0.2**: c_offer 880.97, accept_rate 0.3.

| K | Contacted | Profit (i) risk | Profit (ii) expected profit | Churners reached (i / ii) | CLTV saved (i / ii) | (ii) - (i) [95% CI] |
|---:|---:|---:|---:|---|---|---|
| 5% | 53 | 4,206 | 8,825 | 45 / 36 | 50,898 / 55,516 | +4,619 [-2,803, +16,326] |
| 10% | 106 | -5,627 | 9,485 | 80 / 71 | 87,756 / 102,867 | +15,111 [+2,265, +30,777] `*` |
| 15% | 159 | -14,506 | 525 | 110 / 100 | 125,568 / 140,599 | +15,031 [+226, +27,477] `*` |
| 20% | 211 | -24,691 | -11,559 | 141 / 128 | 161,194 / 174,326 | +13,132 [-1,217, +25,867] |
| 30% | 317 | -56,505 | -45,634 | 192 / 178 | 222,762 / 233,633 | +10,871 [-2,370, +26,284] |

#### Conclusions

- **Per-customer costs matter only in the selective regime.** Across 48 (model, offer_frac, accept_rate) cells the calibrated per-customer Bayes rule is significantly cheaper than one global threshold in 9 (Logistic Regression 1, MLP 3, XGBoost 5), and the global threshold is never significantly cheaper. All significant cells have break-even probability 0.33-0.67.
- **Under a fixed budget, ranking by expected profit beats ranking by churn probability**: the profit ranking earns more in 15 of 15 (model, K) cases, significantly in 7 (Logistic Regression K=10%, Logistic Regression K=15%, MLP K=10%, MLP K=15%, MLP K=30%, XGBoost K=10%, XGBoost K=15%). The profit ranking reaches *fewer* churners (1,540 vs 1,706 summed over models and budgets at the flag setting) but more valuable ones (CLTV saved 2,130,296 vs 1,957,117): it trades some risk for value.
- **The offer cost does not change which ranking wins** at a fixed budget (it cancels), but it decides whether the campaign pays at all: with offer_frac 0.2 some campaigns lose money (K = 10% (risk ranking), K = 15% (risk ranking), K = 20% (profit ranking), K = 20% (risk ranking), K = 30% (profit ranking), K = 30% (risk ranking) for at least one model), so a larger budget is not always better.
- c_offer and accept_rate are assumptions; the regime map shows which values would change the decision.

## 9. Stage 6: SHAP Explanations

### Stage 6 – SHAP Explanations

Generated by `src/churn/reporting/shap_report.py` from the outputs of `src/churn/explain/shap_lr.py`, `shap_xgb.py` and `shap_analysis.py`. The scripts use only the saved models, probabilities and feature files; nothing is retrained. All SHAP values are computed on the **test** set.

#### Method

- **Logistic Regression:** LinearExplainer on the std (StandardScaler) features the model was trained on, background = training set (n=4929).
- **XGBoost:** TreeExplainer (tree_path_dependent) on the raw (unscaled) features. The saved booster also holds the rounds trained after the best iteration; predictions use the first 113 trees, so the explainer is given exactly those (checked against the saved test probabilities, max error 1.4e-07).
- SHAP values explain the model's **raw output, the log-odds of the uncalibrated model**. The calibrated probabilities used by the cost rules are a monotone transformation of that output (Platt or isotonic), so calibration does not change which features drive a prediction or their ranking.
- Additivity (base value + sum of SHAP = model log-odds) holds to 1.3e-15 (LR) and 1.7e-06 (XGBoost).
- Plots show the **raw (unscaled) feature values** for readability; for LR the SHAP values themselves come from the standardised inputs.

#### Global explanations

##### Logistic Regression

Base value (mean log-odds): -0.6593.

![Logistic Regression beeswarm](plots/shap/beeswarm_logistic_regression.png)

![Logistic Regression mean SHAP](plots/shap/bar_logistic_regression.png)

![Logistic Regression dependence](plots/shap/dependence_logistic_regression.png)

##### XGBoost

Base value (mean log-odds): 0.0080.

![XGBoost beeswarm](plots/shap/beeswarm_xgboost.png)

![XGBoost mean SHAP](plots/shap/bar_xgboost.png)

![XGBoost dependence](plots/shap/dependence_xgboost.png)

Top 5 features by mean |SHAP| on test: **Logistic Regression**: LogTotalCharges, InternetService_Fiber_optic, Contract_Month_to_month, Contract_Two_year, InternetService_No; **XGBoost**: Contract_Month_to_month, tenure, FiberNoSupport, Contract_Two_year, InternetService_Fiber_optic.

#### Feature rankings compared

Top 15 features by LR mean |SHAP|, with their rank (out of 34) by LR mean |SHAP|, XGBoost mean |SHAP| and LR |coefficient| (standardised continuous features, 0/1 binaries).

| Feature | LR SHAP rank | XGBoost SHAP rank | LR coefficient rank | LR mean abs SHAP | XGBoost mean abs SHAP | LR coefficient |
|---|---:|---:|---:|---:|---:|---:|
| LogTotalCharges | 1 | 11 | 5 | 0.583 | 0.085 | -0.731 |
| InternetService_Fiber_optic | 2 | 5 | 3 | 0.432 | 0.170 | +0.875 |
| Contract_Month_to_month | 3 | 1 | 4 | 0.386 | 0.671 | +0.781 |
| Contract_Two_year | 4 | 4 | 2 | 0.375 | 0.173 | -1.029 |
| InternetService_No | 5 | 10 | 1 | 0.364 | 0.092 | -1.087 |
| NumServices | 6 | 30 | 6 | 0.360 | 0.004 | +0.442 |
| PaperlessBilling | 7 | 9 | 10 | 0.174 | 0.115 | +0.361 |
| TechSupport | 8 | 18 | 8 | 0.166 | 0.031 | -0.406 |
| OnlineSecurity | 9 | 16 | 9 | 0.158 | 0.035 | -0.383 |
| tenure | 10 | 2 | 18 | 0.121 | 0.379 | -0.139 |
| OnlineBackup | 11 | 22 | 12 | 0.116 | 0.018 | -0.257 |
| StreamingMovies | 12 | 13 | 13 | 0.106 | 0.072 | +0.224 |
| PaymentMethod_Mailed_check | 13 | 28 | 11 | 0.100 | 0.004 | -0.287 |
| StreamingTV | 14 | 17 | 14 | 0.082 | 0.032 | +0.175 |
| Dependents | 15 | 14 | 15 | 0.073 | 0.038 | -0.171 |

| Spearman rank correlation | All features | Top 15 (by LR SHAP) |
|---|---:|---:|
| LR SHAP vs XGBoost SHAP | 0.365 | 0.504 |
| LR SHAP vs LR coefficient | 0.939 | 0.857 |
| XGBoost SHAP vs LR coefficient | 0.310 | 0.286 |

#### Grouped SHAP

Related features are grouped (`src/churn/explain/feature_groups.py`, every feature in exactly one group) and each customer's SHAP values are summed within a group, so a group's value is its total contribution to the log-odds; the grouped values still add up to the customer's total. Mean |grouped SHAP| can be smaller than the sum of the members' own mean |SHAP| when members push in opposite directions (for example the one-hot columns of one variable).

| Group | Features | LR mean abs grouped SHAP | LR rank | XGBoost mean abs grouped SHAP | XGBoost rank |
|---|---|---:|---:|---:|---:|
| internet | InternetService_DSL, InternetService_Fiber_optic, InternetService_No, FiberNoSupport | 0.698 | 1 | 0.374 | 3 |
| tenure/history | tenure, LogTotalCharges, IsNewCustomer, AvgMonthlyCharge, ChargeIncrease | 0.690 | 2 | 0.497 | 2 |
| contract | Contract_Month_to_month, Contract_One_year, Contract_Two_year | 0.671 | 3 | 0.825 | 1 |
| service counts | NumAddonServices, NumServices | 0.327 | 4 | 0.006 | 10 |
| add-on services | OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport | 0.315 | 5 | 0.057 | 7 |
| payment | PaymentMethod_Bank_transfer_automatic, PaymentMethod_Credit_card_automatic, PaymentMethod_Electronic_check, PaymentMethod_Mailed_check, IsAutoPayment, PaperlessBilling | 0.219 | 6 | 0.195 | 4 |
| streaming | StreamingTV, StreamingMovies | 0.151 | 7 | 0.088 | 6 |
| demographics | gender, SeniorCitizen, Partner, Dependents, LivesAlone | 0.094 | 8 | 0.048 | 8 |
| phone | PhoneService, MultipleLines | 0.079 | 9 | 0.032 | 9 |
| monthly charge | MonthlyCharges | 0.016 | 10 | 0.127 | 5 |

![LR grouped SHAP](plots/shap/grouped_bar_logistic_regression.png)

![XGBoost grouped SHAP](plots/shap/grouped_bar_xgboost.png)

| Agreement between LR and XGBoost rankings | Items | Spearman | p-value |
|---|---:|---:|---:|
| Feature level | 34 features | 0.365 | 0.034 |
| Group level | 10 groups | 0.527 | 0.117 |

The models agree more on *which kinds* of information matter than on individual features (Spearman 0.53 for groups vs 0.37 for features). Both put contract, internet, tenure/history in their top three groups. The largest disagreement is 'service counts' (rank 4 for LR, 10 for XGBoost). With only 10 groups the group-level correlation is imprecise (p = 0.12).

> **Competitor reasons cannot be explained by any model on this dataset.** 92 of the 245 test churners with an explainable reason (38%) name a competitor (better offer, devices, data or speeds). None of the features describes what competitors offer, so no model built on these data can attribute those churns to their stated cause, however it is grouped.

#### Example customers

For each model, one customer from each group at the model's flat validation-selected threshold (`artifacts/cost_<model>.json`): the one whose churn probability is closest to the group median, i.e. a typical case rather than an extreme one. Probabilities are the uncalibrated model outputs that threshold applies to. Drivers = the five largest |SHAP| contributions (positive pushes towards churn).

##### Logistic Regression (threshold 0.45)

| Group | Test row | Customer | p | Main drivers (feature = value: SHAP) |
|---|---:|---|---:|---|
| caught churner (TP) | 769 | 9050-QLROH | 0.787 | InternetService_Fiber_optic = 1: +0.49; Contract_Month_to_month = 1: +0.35; Contract_Two_year = 0: +0.25; InternetService_No = 0: +0.24; LogTotalCharges = 7.38: -0.21 |
| missed churner (FN) | 98 | 9039-RBEEE | 0.318 | PhoneService = 0: +0.38; InternetService_Fiber_optic = 0: -0.38; Contract_Month_to_month = 1: +0.35; TechSupport = 1: -0.29; LogTotalCharges = 7.54: -0.28 |
| flagged non-churner (FP) | 459 | 6704-UTUKK | 0.662 | PhoneService = 0: +0.38; InternetService_Fiber_optic = 0: -0.38; Contract_Month_to_month = 1: +0.35; Contract_Two_year = 0: +0.25; InternetService_No = 0: +0.24 |

![Logistic Regression TP](plots/shap/waterfall_logistic_regression_tp.png)

![Logistic Regression FN](plots/shap/waterfall_logistic_regression_fn.png)

![Logistic Regression FP](plots/shap/waterfall_logistic_regression_fp.png)

##### XGBoost (threshold 0.44)

| Group | Test row | Customer | p | Main drivers (feature = value: SHAP) |
|---|---:|---|---:|---|
| caught churner (TP) | 773 | 2386-LAHRK | 0.762 | tenure = 1: +0.70; Contract_Month_to_month = 1: +0.56; FiberNoSupport = 0: -0.21; InternetService_Fiber_optic = 0: -0.18; PaymentMethod_Electronic_check = 0: -0.15 |
| missed churner (FN) | 531 | 6682-QJDGB | 0.304 | Contract_Month_to_month = 1: +0.46; tenure = 40: -0.44; InternetService_Fiber_optic = 0: -0.24; FiberNoSupport = 0: -0.16; PaymentMethod_Electronic_check = 0: -0.13 |
| flagged non-churner (FP) | 677 | 3587-PMCOY | 0.630 | Contract_Month_to_month = 0: -0.91; AvgMonthlyCharge = 106.50: +0.37; MonthlyCharges = 98.90: +0.23; tenure = 10: +0.22; PaymentMethod_Electronic_check = 1: +0.20 |

![XGBoost TP](plots/shap/waterfall_xgboost_tp.png)

![XGBoost FN](plots/shap/waterfall_xgboost_fn.png)

![XGBoost FP](plots/shap/waterfall_xgboost_fp.png)

#### Agreement with stated churn reasons

> **This is a weak check.** The reason categories and the feature categories below are a hand-made judgement, and churn reasons are self-reported. No model feature measures what competitors offer, so churners who give a competitor reason cannot agree by construction. Churn Reason is never a model input.

Test churners: 280 (missing reason: 0).

##### Stated reasons (test churners)

| Churn Reason | Count | Category |
|---|---:|---|
| Attitude of support person | 35 | support |
| Competitor offered higher download speeds | 29 | competitor |
| Don't know | 28 | other |
| Competitor had better devices | 25 | competitor |
| Competitor offered more data | 22 | competitor |
| Price too high | 20 | price |
| Attitude of service provider | 20 | support |
| Competitor made better offer | 16 | competitor |
| Service dissatisfaction | 13 | product/service |
| Lack of self-service on Website | 12 | support |
| Network reliability | 10 | product/service |
| Extra data charges | 9 | price |
| Long distance charges | 8 | price |
| Product dissatisfaction | 7 | product/service |
| Lack of affordable download/upload speed | 7 | price |
| Moved | 7 | other |
| Limited range of services | 6 | product/service |
| Poor expertise of phone support | 4 | support |
| Poor expertise of online support | 2 | support |

| Category | Test churners |
|---|---:|
| price | 44 |
| competitor | 92 |
| product/service | 36 |
| support | 73 |
| other | 35 |

##### Reason → category (all reasons)

| Churn Reason | Category |
|---|---|
| Extra data charges | price |
| Lack of affordable download/upload speed | price |
| Long distance charges | price |
| Price too high | price |
| Competitor had better devices | competitor |
| Competitor made better offer | competitor |
| Competitor offered higher download speeds | competitor |
| Competitor offered more data | competitor |
| Limited range of services | product/service |
| Network reliability | product/service |
| Product dissatisfaction | product/service |
| Service dissatisfaction | product/service |
| Attitude of service provider | support |
| Attitude of support person | support |
| Lack of self-service on Website | support |
| Poor expertise of online support | support |
| Poor expertise of phone support | support |
| Deceased | other |
| Don't know | other |
| Moved | other |

##### Feature → category (all features)

| Category | Features |
|---|---|
| price | AvgMonthlyCharge, ChargeIncrease, MonthlyCharges |
| competitor | (none) |
| product/service | DeviceProtection, FiberNoSupport, InternetService_DSL, InternetService_Fiber_optic, InternetService_No, MultipleLines, NumAddonServices, NumServices, OnlineBackup, PhoneService, StreamingMovies, StreamingTV |
| support | OnlineSecurity, TechSupport |
| other | (none) |
| none | Contract_Month_to_month, Contract_One_year, Contract_Two_year, Dependents, IsAutoPayment, IsNewCustomer, LivesAlone, LogTotalCharges, PaperlessBilling, Partner, PaymentMethod_Bank_transfer_automatic, PaymentMethod_Credit_card_automatic, PaymentMethod_Electronic_check, PaymentMethod_Mailed_check, SeniorCitizen, gender, tenure |

##### Agreement vs permutation baseline

A churner agrees when any of their top-3 **positive** SHAP features falls in the category of their stated reason. Churners with an 'other' reason are excluded. Baseline: reasons shuffled among the evaluated churners (1,000 permutations, seed 42, category counts kept); p-value = share of permutations at least as high as observed.

| Model | Category | Churners | Agreement | Permutation mean | p-value |
|---|---|---:|---:|---:|---:|
| Logistic Regression | **overall** | 245 | 11.4% | 12.8% | 0.964 |
| Logistic Regression | **overall without competitor** | 153 | 18.3% | 20.1% | 0.958 |
| Logistic Regression | competitor | 92 | 0.0% | 0.0% | 1.000 |
| Logistic Regression | price | 44 | 0.0% | 0.0% | 1.000 |
| Logistic Regression | product/service | 36 | 77.8% | 86.9% | 0.964 |
| Logistic Regression | support | 73 | 0.0% | 0.0% | 1.000 |
| XGBoost | **overall** | 245 | 13.5% | 14.1% | 0.716 |
| XGBoost | **overall without competitor** | 153 | 21.6% | 22.3% | 0.672 |
| XGBoost | competitor | 92 | 0.0% | 0.0% | 1.000 |
| XGBoost | price | 44 | 25.0% | 18.4% | 0.148 |
| XGBoost | product/service | 36 | 61.1% | 73.7% | 0.975 |
| XGBoost | support | 73 | 0.0% | 0.0% | 1.000 |

#### Link to budget targeting

Calibrated probabilities, accept_rate 0.3, offer_frac 0.1 (c_offer 440.48), budget K = 10% of test customers. Customers picked by the expected-profit ranking but not the risk ranking (profit only), the reverse (risk only), and by both. 'Churned' is the realised test outcome, shown for context. Mean |SHAP| is for the model's top 5 features.

##### Logistic Regression (k = 106)

| Group | n | Mean CLTV | Mean p (calibrated) | Churned | Month-to-month | One year | Two year | abs SHAP LogTotalCharges | abs SHAP InternetService_Fiber_optic | abs SHAP Contract_Month_to_month | abs SHAP Contract_Two_year | abs SHAP InternetService_No |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Profit only | 46 | 5,357 | 0.565 | 52% | 100% | 0% | 0% | 0.49 | 0.48 | 0.35 | 0.25 | 0.24 |
| Risk only | 46 | 2,686 | 0.743 | 72% | 100% | 0% | 0% | 0.76 | 0.48 | 0.35 | 0.25 | 0.24 |
| Both | 60 | 4,736 | 0.763 | 85% | 100% | 0% | 0% | 0.81 | 0.48 | 0.35 | 0.25 | 0.24 |

##### XGBoost (k = 106)

| Group | n | Mean CLTV | Mean p (calibrated) | Churned | Month-to-month | One year | Two year | abs SHAP Contract_Month_to_month | abs SHAP tenure | abs SHAP FiberNoSupport | abs SHAP Contract_Two_year | abs SHAP InternetService_Fiber_optic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Profit only | 49 | 5,292 | 0.580 | 59% | 100% | 0% | 0% | 0.52 | 0.32 | 0.28 | 0.07 | 0.18 |
| Risk only | 49 | 2,774 | 0.724 | 78% | 100% | 0% | 0% | 0.54 | 0.43 | 0.32 | 0.07 | 0.17 |
| Both | 57 | 4,604 | 0.802 | 74% | 100% | 0% | 0% | 0.56 | 0.53 | 0.35 | 0.07 | 0.15 |

#### Conclusions

- **The two models rely on different features.** LR ranks LogTotalCharges, InternetService_Fiber_optic, Contract_Month_to_month highest; XGBoost ranks Contract_Month_to_month, tenure, FiberNoSupport highest. Over all features the Spearman correlation of the SHAP rankings is 0.37. For LR, SHAP and |coefficient| rankings agree closely (0.94), as expected for a linear model; they differ only through the spread of each feature.
- **Stated churn reasons are not recovered.** Agreement between top SHAP features and the stated reason does not beat the shuffled-reason baseline for either model (Logistic Regression 11.4% vs 12.8%, p = 0.96; XGBoost 13.5% vs 14.1%, p = 0.72). Product/service features appear in almost every churner's top features, so that category 'agrees' often, but no more than it does with shuffled reasons. Logistic Regression: price 0%, product/service 78%, support 0%; XGBoost: price 25%, product/service 61%, support 0%. With a hand-made mapping and self-reported reasons, this neither validates nor refutes the explanations.
- **Profit ranking picks valuable, less certain churners.** With LR, the customers only the profit ranking picks have mean CLTV 5,357 vs 2,686 and mean churn probability 0.57 vs 0.74 (XGBoost: 5,292 vs 2,774). Contract does not separate the groups: all selected customers are on month-to-month contracts.

## 10. Reproducing the Results

```bash
./run_pipeline.sh                        # full pipeline (EDA → features → CLTV join → models → flat cost → calibration
                                         #   → decision rules (flat + cltv) → threshold stability → budget targeting
                                         #   → SHAP explanations → reports)
./run_pipeline.sh --c-fn 800 --c-fp 50   # other flat costs
./run_pipeline.sh --c-offer 50 --accept-rate 0.5   # other CLTV-mode assumptions
./run_pipeline.sh --offer-frac 0.1                 # c_offer = 0.1 x mean training-set CLTV
```
