@echo off
rem Runs the full churn pipeline on Windows. All human-readable outputs go to results\.
rem Optional cost overrides: run_pipeline.bat --c-fn 500 --c-fp 100 --c-offer 100 --accept-rate 0.3
rem (or --offer-frac F instead of --c-offer: c_offer = F x mean training-set CLTV)
setlocal
cd /d "%~dp0"
rem Reports contain non-ASCII characters; force UTF-8 instead of the Windows code page.
set PYTHONUTF8=1
set PY=venv\Scripts\python.exe
set SRC=src\churn
if not exist results mkdir results

%PY% %SRC%\eda.py > results\eda_report.txt || exit /b 1
%PY% %SRC%\features.py > results\features_report.txt || exit /b 1
%PY% %SRC%\cltv_data.py || exit /b 1
for %%m in (logistic_regression mlp xgboost) do (
    %PY% %SRC%\models\train_%%m.py || exit /b 1
)
for %%m in (logistic_regression mlp xgboost) do (
    %PY% %SRC%\cost\cost_%%m.py %* || exit /b 1
)
%PY% %SRC%\cost\cost_compare.py %* || exit /b 1
%PY% %SRC%\cost\calibration.py %* || exit /b 1
rem Stage 5: the decision-rule stage runs in both cost modes (the mode given last wins).
for %%c in (flat cltv) do (
    %PY% %SRC%\cost\decision_rules.py %* --cost-mode %%c || exit /b 1
)
%PY% %SRC%\cost\threshold_stability.py %* || exit /b 1
%PY% %SRC%\reporting\cltv_report.py || exit /b 1
%PY% %SRC%\cost\budget_targeting.py %* || exit /b 1
%PY% %SRC%\reporting\budget_report.py || exit /b 1
rem Stage 6: SHAP explanations (saved models only, no flags needed)
%PY% %SRC%\explain\shap_lr.py || exit /b 1
%PY% %SRC%\explain\shap_xgb.py || exit /b 1
%PY% %SRC%\explain\shap_analysis.py || exit /b 1
%PY% %SRC%\explain\grouped_shap.py || exit /b 1
%PY% %SRC%\reporting\shap_report.py || exit /b 1
%PY% %SRC%\reporting\build_all_results.py || exit /b 1
