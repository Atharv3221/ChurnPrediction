"""Single source of truth for project paths. Every script imports from here."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA = DATA_DIR / "raw" / "data.csv"
CLEAN_DATA = DATA_DIR / "interim" / "data_clean.csv"
PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Stage 5: IBM 33-column release (only CLTV and Churn Reason are used, never as model features)
IBM_33COL_DATA = DATA_DIR / "raw" / "telco_ibm_33col.xlsx"
CHURN_REASONS = ARTIFACTS_DIR / "churn_reasons.csv"
CLTV_JOIN = ARTIFACTS_DIR / "cltv_join.json"

# Stage 6: SHAP explanations
SHAP_PLOTS_DIR = PLOTS_DIR / "shap"
SHAP_ANALYSIS = ARTIFACTS_DIR / "shap_analysis.json"
