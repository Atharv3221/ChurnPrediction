"""Every dashboard page renders without exceptions, with default and with non-default sidebar settings."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from churn.paths import ARTIFACTS_DIR

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["overview", "data_view", "models", "cost_explorer", "sensitivity", "calibration", "budget", "explanations",
         "customer", "reports"]
SETTINGS = {
    "default": {},
    "cltv_calibrated_xgboost": {"model": "xgboost", "cost_mode": "cltv", "calibrated": True},
    "mlp_flat_other_costs": {"model": "mlp", "c_fn": 800, "c_fp": 50},
}

pytestmark = pytest.mark.skipif(not (ARTIFACTS_DIR / "shap_analysis.json").exists(),
                                reason="pipeline artifacts missing; run ./run_pipeline.sh first")


@pytest.mark.parametrize("name", list(SETTINGS))
def test_every_page_renders(name):
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in SETTINGS[name].items():
        at.session_state[f"cfg_{k}"] = v   # stored settings (see app/components/state.py)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    failed = {}
    for page in PAGES:
        at.switch_page(f"pages/{page}.py").run()
        if at.exception:
            failed[page] = [e.message[:300] for e in at.exception]
    assert not failed, failed
