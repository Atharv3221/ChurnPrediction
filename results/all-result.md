# Customer Churn Prediction – All Results

_Generated 2026-12-03 by `build_all_results.py` from the reports in `results/`. Do not edit by hand; rerun the script instead._

## Contents

- [1. Project Overview & Progress](#1-project-overview--progress)
- [2. Exploratory Data Analysis](#2-exploratory-data-analysis)
- [3. Feature Extraction & Scaling](#3-feature-extraction--scaling)
- [4. Model Results](#4-model-results)
- [5. Cost-Sensitive Analysis](#5-cost-sensitive-analysis)
- [6. Probability Calibration](#6-probability-calibration)
- [7. Reproducing the Results](#7-reproducing-the-results)

## 1. Project Overview & Progress

### Customer Churn Prediction – Results & Progress

Telco customer churn prediction with **cost-sensitive decision thresholds** and (upcoming) **SHAP explanations**.
Every human-readable output of the project lives in this folder. Model binaries and prediction files stay in
`../artifacts/` because the scripts read them as inputs.

_Last updated: 2026-12-03_

#### Progress

| Stage | Status | Output |
|---|---|---|
| 1. Missing values + EDA | Done | [eda_report.txt](eda_report.txt), `plots/` |
| 2. Feature extraction + scaling | Done | [features_report.txt](features_report.txt) |
| 3. Imbalance-aware models (LogReg, MLP, XGBoost) | Done | [logistic_regression.md](logistic_regression.md), [mlp.md](mlp.md), [xgboost.md](xgboost.md) |
| 4. Cost-sensitive threshold selection | Done (placeholder costs) | [cost_comparison.md](cost_comparison.md), `cost_<model>.md` |
| 4b. Probability calibration experiment | Done (placeholder costs) | [calibration_report.md](calibration_report.md), `plots/calibration_<model>.png` |
| 5. Real business costs (C_FN, C_FP) | **To do** | rerun stage 4 with real values |
| 6. SHAP analysis | **To do** | – |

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

#### Files in this folder

| File | Contents |
|---|---|
| `eda_report.txt` | Missing-value handling, summary statistics, churn rate by every category, correlations |
| `features_report.txt` | Feature list, split sizes, scaling checks |
| `logistic_regression.md`, `mlp.md`, `xgboost.md` | Per-model training and evaluation at 0.50 and at the F2-optimized threshold |
| `cost_logistic_regression.md`, `cost_mlp.md`, `cost_xgboost.md` | Per-model cost analysis and cost-ratio sensitivity |
| `cost_comparison.md` | Cross-model comparison, model selection and bootstrap significance |
| `calibration_report.md` | Platt/isotonic calibration, reliability, textbook-vs-swept threshold at every cost ratio |
| `plots/` | EDA charts, validation cost curves and reliability diagrams |

#### How to reproduce

```bash
./run_pipeline.sh                          # full pipeline with placeholder costs
./run_pipeline.sh --c-fn 800 --c-fp 50     # with real business costs
```

The pipeline uses the project virtual environment in `venv/`, with dependencies pinned in `requirements.txt`.

#### Next steps

1. Replace C_FN/C_FP with real business numbers and rerun. With calibrated probabilities, the threshold can be
   set directly to C_FP/(C_FP+C_FN) instead of being re-swept on validation.
2. SHAP analysis:
   - LinearExplainer for the selected Logistic Regression.
   - TreeExplainer for XGBoost, to compare against it.
   - Summary, dependence and per-customer waterfall plots.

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

## 7. Reproducing the Results

```bash
./run_pipeline.sh                        # full pipeline (EDA → features → models → cost → calibration → this file)
./run_pipeline.sh --c-fn 800 --c-fp 50   # with real business costs
```
