# Cost-Sensitive Churn Prediction

Churn prediction on the IBM Telco Customer Churn dataset (7,043 customers, 26.5% churn). Three imbalance-aware
models (Logistic Regression, MLP, XGBoost) are trained on a stratified 70/15/15 split. The decision threshold
is then chosen to minimise expected cost on the validation set:

**cost = missed churners × C_FN + unneeded offers × C_FP**

With the placeholder costs C_FN = 500 and C_FP = 100, Logistic Regression at threshold 0.45 has the lowest validation
cost. Its test cost is 44,600, against 140,000 for contacting nobody. The three models are statistically tied.
Full results and progress are in [`results/README.md`](results/README.md), and every report is collected in
[`results/all-result.md`](results/all-result.md).

## Project structure

```
data/
  raw/data.csv                 original dataset
  interim/data_clean.csv       cleaned data
  processed/                   model-ready features and labels per split
src/churn/
  paths.py                     all project paths (pathlib), imported by every script
  eda.py                       stage 1: missing values + EDA
  features.py                  stage 2: features, split, scaling
  cltv_data.py                 stage 5: per-customer CLTV from the IBM 33-column file (cost input only)
  models/                      stage 3: train_logistic_regression.py, train_mlp.py, train_xgboost.py
  cost/                        stage 4: core.py (shared cost logic), cost_<model>.py, cost_compare.py,
                               calibration.py (Platt/isotonic calibration experiment),
                               decision_rules.py, threshold_stability.py, empc.py (stage 5),
                               budget_targeting.py (cost regimes, fixed-budget targeting)
  explain/                     stage 6: shap_lr.py, shap_xgb.py, shap_analysis.py, reason_map.py, agreement.py
  reporting/build_all_results.py, cltv_report.py, budget_report.py, shap_report.py
artifacts/                     models, saved probabilities, cost/metric JSON
results/                       reports (*.md, *.txt), plots/, all-result.md
tests/                         pytest unit tests (cost maths, split integrity)
app/streamlit_app.py           dashboard
run_pipeline.sh                full pipeline (Linux/macOS)
run_pipeline.bat               full pipeline (Windows)
run_app.bat                    start the dashboard (Windows)
```

## Setup

Requires Python 3.12. `requirements.txt` lists only the direct dependencies; pip installs the rest for your platform.

Linux / macOS:
```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

Windows (Command Prompt or PowerShell):
```bat
py -3.12 -m venv venv
venv\Scripts\pip install -r requirements.txt
```

## Run the pipeline

```bash
./run_pipeline.sh                          # placeholder costs (C_FN=500, C_FP=100)
./run_pipeline.sh --c-fn 800 --c-fp 50     # other flat costs
./run_pipeline.sh --c-offer 50 --accept-rate 0.5   # other CLTV-mode assumptions
./run_pipeline.sh --offer-frac 0.1                 # c_offer = 0.1 x mean training-set CLTV
```

The data step needs `data/raw/telco_ibm_33col.xlsx` (IBM's 33-column Telco release) for the CLTV column.
Each run computes both cost modes: the flat baseline (`--c-fn`, `--c-fp`) and the per-customer CLTV model
(`--c-offer`, `--accept-rate`).

On Windows, use the batch file with the same flags (in PowerShell, prefix it with `.\`):

```bat
run_pipeline.bat
run_pipeline.bat --c-fn 800 --c-fp 50
```

Individual stages run from the project root, with the same flags:

```bash
venv/bin/python src/churn/cost/cost_logistic_regression.py --c-fn 500 --c-fp 100
venv/bin/python src/churn/cost/cost_compare.py --c-fn 500 --c-fp 100
venv/bin/python src/churn/cost/calibration.py --c-fn 500 --c-fp 100
```

Run the tests from the project root (`venv\Scripts\python -m pytest` on Windows):

```bash
venv/bin/python -m pytest
```

On Windows, use `venv\Scripts\python` instead, and set `PYTHONUTF8=1` first (`set PYTHONUTF8=1` in Command
Prompt, `$env:PYTHONUTF8=1` in PowerShell) so the reports, which contain non-ASCII characters, are written as UTF-8.
The batch files already do this.

## Start the app

```bash
venv/bin/streamlit run app/streamlit_app.py      # Linux / macOS
run_app.bat                                      # Windows
```

Then open http://localhost:8501. The app is read-only: it loads the saved artifacts and results and recomputes costs,
thresholds and rankings live from `artifacts/*_probs.csv` through `src/churn/cost/core.py`, so it never retrains.

The sidebar settings apply to every page: model (LR, MLP, XGBoost), cost model (flat C_FN/C_FP or per-customer
CLTV with offer_frac and accept_rate), calibrated probabilities on or off, and a reset to the pipeline defaults.
Pages, grouped in the navigation:

- **Start:** Overview (where the current settings draw the line, key numbers, main findings)
- **Data and models:** Data (segment filters, churn rate by feature, distributions), Models (ROC/PR curves,
  metrics, bootstrap comparison)
- **Decisions:** Cost explorer, Sensitivity (cost ratio and cost-setting grid), Calibration, Budget targeting
- **Explanations:** Explanations (SHAP, feature groups, agreement with stated reasons), Customer view
- **Files:** Reports (every report in `results/`, with downloads)

![Overview](docs/screenshots/overview.png)

| Cost explorer | Customer view |
|---|---|
| ![Cost explorer](docs/screenshots/cost_explorer.png) | ![Customer view](docs/screenshots/customer_view.png) |

When you edit files under `app/components/`, restart the server (stop it and run the command again). Streamlit
re-runs edited page files automatically but keeps already-imported helper modules in memory.

The IBM Plex Sans font files are bundled in `app/static/fonts/` (SIL Open Font License) and served by Streamlit's
static file serving, so the app looks the same offline.

**Design.** Warm paper background, near-black text and a single amber accent reserved for risk, cost and the
decision threshold; muted neutrals everywhere else. IBM Plex Sans, IBM's own typeface for an IBM dataset, with
tabular figures for cost columns. Each model keeps one colour on every chart (blue, magenta, green; checked for
colour-blind separation in light and dark mode) plus its own marker and line style. The theme lives in
`.streamlit/config.toml` (light and dark) and `app/style.css`; the shared Plotly template in
`app/components/theme.py`. The app opens in the light theme even when the system prefers dark; dark mode stays available from the app menu (top right) and is remembered.

## Run with Docker

The image installs the dependencies, runs the full pipeline and the tests at build time (so it needs no local
`artifacts/`), then serves the dashboard:

```bash
docker build -t churn-dashboard .
docker run --rm -p 8501:8501 churn-dashboard      # then open http://localhost:8501
```

Other pipeline costs are passed at build time with the same flags as `run_pipeline.sh`:

```bash
docker build -t churn-dashboard --build-arg PIPELINE_ARGS="--c-fn 800 --c-fp 50 --offer-frac 0.1" .
```

The container runs as a non-root user and has a health check on Streamlit's `/_stcore/health` endpoint.

## Status

Stages 1–4 (EDA, features, models, cost-sensitive thresholds) are done, plus a probability calibration
experiment. After Platt or isotonic calibration (fitted on out-of-fold training predictions), the textbook threshold
C_FP/(C_FP+C_FN) gives a test cost within bootstrap noise of the validation-swept threshold. See
[`results/calibration_report.md`](results/calibration_report.md).

Stage 5 is done: costs per customer from IBM's CLTV score (a missed churner costs their CLTV; an offer costs
`c_offer` and keeps a contacted churner with probability `accept_rate`, both assumptions set by flags). The flat
costs are kept as the baseline. With calibrated probabilities, the per-customer Bayes rule
p > c_offer / (accept_rate × CLTV) is the cheapest rule for every model, but not significantly cheaper than a
global threshold swept on validation. See [`results/cltv_cost_report.md`](results/cltv_cost_report.md).
The cost-regime experiment ([`results/budget_targeting_report.md`](results/budget_targeting_report.md)) sets the
offer cost as a fraction of mean CLTV. The per-customer rule is significantly cheaper only in the selective regime,
where roughly a third to two thirds of an average customer's churn probability is needed to break even. With a fixed
campaign budget, ranking by expected profit beats ranking by churn probability.
Stage 6 is done: SHAP explanations for Logistic Regression and XGBoost
([`results/shap_report.md`](results/shap_report.md)). The two models rank features differently (Spearman
0.37). Their explanations do not match customers' stated churn reasons better than chance, a weak
check because the reason/feature mapping is hand-made. The profit ranking's extra picks are valuable customers with
lower churn probability.
