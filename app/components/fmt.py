"""Number formatting used on every page."""
import math


def money(x):
    """Costs and profits: thousands separators, no decimals (e.g. 44,600)."""
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.0f}"


def signed(x):
    return "–" if x is None else f"{x:+,.0f}"


def prob(x):
    """Probabilities and thresholds: 2 decimals (e.g. 0.45)."""
    return "–" if x is None else f"{x:.2f}"


def pct(x):
    """Shares and rates: percentage with 1 decimal (e.g. 85.7%)."""
    return "–" if x is None else f"{x:.1%}"
