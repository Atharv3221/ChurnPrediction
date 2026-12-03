#!/usr/bin/env bash
# Runs the full churn pipeline. All human-readable outputs go to results/.
# Optional cost overrides: ./run_pipeline.sh --c-fn 500 --c-fp 100 --c-offer 100 --accept-rate 0.3
# (or --offer-frac F instead of --c-offer: c_offer = F x mean training-set CLTV)
set -euo pipefail
cd "$(dirname "$0")"
PY=venv/bin/python
SRC=src/churn
mkdir -p results

$PY $SRC/eda.py > results/eda_report.txt
$PY $SRC/features.py > results/features_report.txt
$PY $SRC/cltv_data.py
for m in logistic_regression mlp xgboost; do
    $PY $SRC/models/train_$m.py
done
for m in logistic_regression mlp xgboost; do
    $PY $SRC/cost/cost_$m.py "$@"
done
$PY $SRC/cost/cost_compare.py "$@"
$PY $SRC/cost/calibration.py "$@"
# Stage 5: the decision-rule stage runs in both cost modes (the mode given last wins).
for mode in flat cltv; do
    $PY $SRC/cost/decision_rules.py "$@" --cost-mode $mode
done
$PY $SRC/cost/threshold_stability.py "$@"
$PY $SRC/reporting/cltv_report.py
$PY $SRC/cost/budget_targeting.py "$@"
$PY $SRC/reporting/budget_report.py
# Stage 6: SHAP explanations (saved models only, no flags needed)
$PY $SRC/explain/shap_lr.py
$PY $SRC/explain/shap_xgb.py
$PY $SRC/explain/shap_analysis.py
$PY $SRC/explain/grouped_shap.py
$PY $SRC/reporting/shap_report.py
$PY $SRC/reporting/build_all_results.py
