"""Page furniture: CSS, page headers, key-number cards, assumption notes, the pipeline diagram."""
from html import escape
from pathlib import Path

import streamlit as st

from components.theme import PALETTE, mode

CSS = (Path(__file__).resolve().parents[1] / "style.css").read_text()


def inject_css():
    p = PALETTE[mode()]
    variables = (":root{" + f"--ch-ink:{p['ink']};--ch-muted:{p['muted']};--ch-border:{p['border']};"
                 f"--ch-card:{p['card']};--ch-accent:{p['accent']};--ch-accent-text:{p['accent_text']};" + "}")
    st.html(f"<style>{variables}\n{CSS}</style>")


# Streamlit starts in the system theme when the config defines both a light and a dark theme, and offers no option
# to change that (it saves "System" as the viewer's choice on its own). On a viewer's first visit, mark the visit and
# store "Light" the way the app menu does, then reload once. Later choices from the menu (Light, Dark or System) are
# kept because the marker is already set. If browser storage is blocked nothing happens.
LIGHT_BY_DEFAULT = """<script>
(function () {
  try {
    // Streamlit keeps one theme choice per path the app is opened on, so the marker is per path too.
    var marker = "churnDashboard-lightDefaultApplied-" + window.location.pathname;
    if (window.localStorage.getItem(marker) === null) {
      window.localStorage.setItem(marker, "1");
      window.localStorage.setItem("stActiveTheme-" + window.location.pathname + "-v2", JSON.stringify("Light"));
      window.location.reload();
    }
  } catch (e) { /* storage unavailable: keep Streamlit's default */ }
})();
</script>"""


def light_by_default():
    st.html(LIGHT_BY_DEFAULT, unsafe_allow_javascript=True)


def header(title, purpose):
    st.title(title)
    st.markdown(purpose)


def cards(items):
    """items: list of dicts with label, value and optional context / accent (bool)."""
    html = "".join(
        f'<div class="ch-card"><div class="label">{escape(i["label"])}</div>'
        f'<div class="value{" accent" if i.get("accent") else ""}">{escape(str(i["value"]))}</div>'
        + (f'<div class="context">{escape(i["context"])}</div>' if i.get("context") else "") + "</div>"
        for i in items)
    st.markdown(f'<div class="ch-cards">{html}</div>', unsafe_allow_html=True)


def note(text):
    """A short note where a result rests on an assumption. `text` may contain **bold** markdown."""
    import re
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))
    st.markdown(f'<div class="ch-note">{body}</div>', unsafe_allow_html=True)


def flow(steps):
    """steps: list of (title, description). Rendered as a numbered row (the stages run in this order)."""
    html = "".join(f'<div class="ch-step"><div class="n">{i}</div><div class="t">{escape(t)}</div>'
                   f'<div class="d">{escape(d)}</div></div>' for i, (t, d) in enumerate(steps, 1))
    st.markdown(f'<div class="ch-flow">{html}</div>', unsafe_allow_html=True)
