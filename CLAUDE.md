# Customer Churn Prediction: project guide

## Goal
Cost-sensitive, explainable churn prediction on the IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn).
Decision thresholds minimise expected business cost (missed churners vs unneeded retention offers), with flat
costs (baseline) or per-customer costs from CLTV (stage 5). SHAP explanations of LR and XGBoost (stage 6).

## Folder map
```
data/raw/data.csv            original IBM Telco CSV
data/raw/telco_ibm_33col.xlsx  IBM 33-column release; ONLY its CLTV column is used (as a cost input)
data/interim/data_clean.csv  cleaned data (written by eda.py)
data/processed/              X_{train,val,test}_{raw,std,norm}.csv, y_{train,val,test}.csv (written by features.py),
                             cltv_{train,val,test}.csv (customerID, CLTV, Churn; same row order; cltv_data.py)
src/churn/paths.py           the ONLY place paths are defined (DATA_DIR, ARTIFACTS_DIR, RESULTS_DIR, ...)
src/churn/eda.py             missing values + EDA plots
src/churn/features.py        feature engineering, stratified split, scaling
src/churn/cltv_data.py       joins the 33-column file by customer ID, checks it, writes cltv_<split>.csv
src/churn/models/            train_logistic_regression.py, train_mlp.py, train_xgboost.py
src/churn/cost/              core.py (ALL cost logic: flat functions, CostModel flat/cltv, Bayes rule, sweeps,
                             cost flags), cost_<model>.py (thin wrappers), cost_compare.py (selection + bootstrap),
                             calibration.py, decision_rules.py (stage 5 rules, both modes), empc.py (EMPC metric),
                             threshold_stability.py, budget_targeting.py (cost regimes + fixed-budget targeting)
src/churn/explain/           shap_lr.py (LinearExplainer, std features, training background), shap_xgb.py
                             (TreeExplainer, raw features, first n_trees_used trees only), shap_analysis.py,
                             reason_map.py (hand-made reason/feature categories), agreement.py, common.py,
                             feature_groups.py (every feature in exactly one group), grouped_shap.py
src/churn/reporting/         build_all_results.py (writes results/all-result.md), cltv_report.py (cltv_cost_report.md),
                             budget_report.py (budget_targeting_report.md), shap_report.py (shap_report.md)
artifacts/                   model binaries, *_probs.csv (split,y_true,proba), *_probs_calibrated.csv (same format),
                             cost_*.json, calibration.json, decision_rules_{flat,cltv}.json, threshold_stability.json, budget_targeting.json,
                             cltv_join.json, churn_reasons.csv (for checking SHAP; NEVER a feature),
                             shap_<model>_values.csv (test row x feature, log-odds), shap_<model>_meta.json,
                             shap_analysis.json, shap_<model>_grouped.csv, shap_grouped.json
                             xgboost_metrics.json
results/                     every human-readable output: *.md, *.txt, plots/, README.md, all-result.md
tests/                       pytest (pytest.ini puts src/ on the path)
app/streamlit_app.py         dashboard entry: theme, global sidebar settings, st.navigation
app/pages/                   one file per page (overview, data_view, models, cost_explorer, sensitivity,
                             calibration, budget, explanations, customer, reports)
app/components/              state.py (sidebar settings), data.py (cached loaders), decisions.py (wrappers around
                             core.py), theme.py (Plotly template, model colours), ui.py (cards, notes), fmt.py
app/style.css, .streamlit/config.toml   theme (light default + dark); docs/screenshots/ three README screenshots
run_pipeline.sh              runs every stage in order (run_pipeline.bat / run_app.bat on Windows)
```

## How to run
```bash
./run_pipeline.sh                          # full pipeline with placeholder costs
./run_pipeline.sh --c-fn 800 --c-fp 50     # other flat costs
./run_pipeline.sh --c-offer 50 --accept-rate 0.5   # other CLTV-mode assumptions
./run_pipeline.sh --offer-frac 0.1          # c_offer = 0.1 x mean TRAINING-set CLTV (wins over --c-offer)
venv/bin/streamlit run app/streamlit_app.py
venv/bin/python -m pytest                  # unit tests
```
Each script also runs on its own from the project root, e.g. `venv/bin/python src/churn/cost/cost_mlp.py --c-fn 500 --c-fp 100`.
Use `venv/bin/python`. `requirements.txt` lists direct dependencies only (pinned); add a new direct import there by hand,
never `pip freeze` (it pins platform-specific packages such as nvidia-nccl that break Windows installs).
Keep `run_pipeline.sh` and `run_pipeline.bat` in sync when stages change.

## Rules
- Split is stratified 70/15/15, `random_state=42`. Validation is used for ALL tuning and threshold choice;
  the test set is scored once and never used for selection.
- C_FN=500 and C_FP=100 are PLACEHOLDERS, always passed as flags (`--c-fn`, `--c-fp`), never hard-coded.
- CLTV mode: costs per customer (FN = CLTV, TP = c_offer + (1 - accept_rate) CLTV, FP = c_offer, TN = 0).
  c_offer=100 and accept_rate=0.3 are ASSUMPTIONS, always flags (`--c-offer`, `--accept-rate`), labelled as such
  in every report. All cost scripts share `core.cost_args`, so the pipeline passes the same flags to every stage;
  `--cost-mode {flat,cltv}` selects the model (flat is the default and the unchanged baseline). The pipeline runs
  decision_rules.py in both modes.
- From the 33-column file only CLTV is used, and only as a cost input. Churn Score, Churn Reason (they leak the
  label), Churn Label/Value and geography are never model inputs. The 34 model features are fixed.
- `--offer-frac` expresses c_offer relative to the mean TRAINING-set CLTV (never validation/test); it overrides
  `--c-offer`, and the resulting c_offer is printed in the reports. Rankings for a fixed budget
  (`core.rank_order`, `core.budget_contact`): by churn probability or by expected profit p x accept_rate x CLTV - c_offer.
  The budget bootstrap keeps the budget fixed in every resample, so c_offer cancels from the ranking difference.
- Selected model: Logistic Regression, threshold 0.45 (lowest validation cost). The three models are
  statistically tied (paired bootstrap).
- Cost maths lives only in `src/churn/cost/core.py`; scripts and the app import it and must not reimplement it.
- Calibration: calibrators are fitted on 5-fold out-of-fold TRAINING predictions, never on validation/test.
  With calibrated probabilities the textbook threshold C_FP/(C_FP+C_FN) matches the swept one within bootstrap
  noise (see results/calibration_report.md). Model selection still uses the uncalibrated probabilities.
- Stage 5 is done: per-customer CLTV costs (results/cltv_cost_report.md). The calibrated per-customer Bayes rule
  p > c_offer / (accept_rate x CLTV) is the cheapest rule on test for every model but not significantly better
  than a swept global threshold. Cost regimes (results/budget_targeting_report.md): the per-customer rule wins
  significantly only in the selective regime (offer_frac / accept_rate about 0.33-0.67), never loses significantly;
  with a fixed budget, ranking by expected profit beats ranking by risk (significant at K = 10% and 15% for all models).
- Stage 6 is done (results/shap_report.md). SHAP explains the raw log-odds of the uncalibrated models on the TEST set;
  calibration is monotone, so rankings are unaffected. The XGBoost file holds 163 rounds but predictions use the first
  n_trees_used (113): always explain exactly those. Reason agreement does not beat the permutation baseline; treat the
  reason check as weak (hand-made mapping, self-reported reasons). Plots go in results/plots/shap/.
- New paths go in `src/churn/paths.py`; scripts import from there, never hard-code or use relative paths.
- `results/all-result.md` is generated: don't edit it by hand. New reports must be added to `build_all_results.py`.
- The app is read-only: it never retrains, it recomputes costs from the saved probabilities. All cost, threshold
  and ranking maths comes from src/churn/cost/core.py (via app/components/decisions.py); never reimplement it in
  the app. Never hard-code result numbers in the app; read them from artifacts/ and results/.
- Sidebar settings are stored under `cfg_<name>` session keys (widgets use `w_<name>`), because Streamlit drops
  widget-bound keys when the page changes. Every chart goes through components.theme.show(); each model keeps its
  colour from theme.MODEL_COLORS. tests/test_app.py renders every page with default and non-default settings.
