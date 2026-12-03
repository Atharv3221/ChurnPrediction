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


SIDEBAR_SCRIPT = """
import sys
for p in ({src!r}, {app!r}):
    sys.path.insert(0, p)
import streamlit as st
from components import state
state.init()
state.sidebar(locked_calibrated=st.session_state.get("lock_reason"))
"""


def _sidebar_app():
    root = Path(APP).resolve().parents[1]
    return AppTest.from_string(SIDEBAR_SCRIPT.format(src=str(root / "src"), app=str(root / "app")), default_timeout=60)


def test_calibrated_toggle_locks_on_calibrated_only_pages():
    # AppTest does not capture the entry script's sidebar after switch_page, so the sidebar is tested directly.
    at = _sidebar_app()
    at.session_state["cfg_calibrated"] = False
    at.session_state["lock_reason"] = "This page always uses calibrated probabilities: expected profit needs them."
    at.run()
    t = [x for x in at.sidebar.toggle if x.label == "Use calibrated probabilities"]
    assert len(t) == 1 and t[0].value is True and t[0].disabled
    assert any("always uses calibrated" in c.value for c in at.sidebar.caption)
    assert at.session_state["cfg_calibrated"] is False          # the stored setting is untouched


def test_calibrated_toggle_free_elsewhere():
    at = _sidebar_app()
    at.session_state["cfg_calibrated"] = False
    at.run()
    t = [x for x in at.sidebar.toggle if x.label == "Use calibrated probabilities"]
    assert len(t) == 1 and not t[0].disabled and t[0].value is False
    t[0].set_value(True).run()
    assert at.session_state["cfg_calibrated"] is True           # the toggle writes the stored setting
