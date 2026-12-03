"""Expected Maximum Profit measure for customer churn (EMPC).

Reference: T. Verbraken, W. Verbeke and B. Baesens (2013), "A Novel Profit Maximizing Metric for Measuring
Classification Performance of Customer Churn Prediction Models", IEEE Transactions on Knowledge and Data
Engineering 25(5), 961-973. doi:10.1109/TKDE.2012.50. (The task brief cites it as Verbraken, Verdonck & Baesens,
2013; the IEEE TKDE paper above is the one that defines EMPC.)

Definition (paper, Sec. 4). A retention campaign targets the customers whose score is above a threshold t.
With pi0 the churn rate and F0(t), F1(t) the fractions of churners and non-churners that are targeted, the average
profit per customer is

    P(t; gamma) = CLV * (gamma * (1 - delta) - phi) * pi0 * F0(t)  -  CLV * (delta + phi) * pi1 * F1(t)

where CLV is the (constant) customer lifetime value, d the cost of the incentive, f the cost of contacting a
customer, delta = d / CLV, phi = f / CLV, and gamma the probability that a targeted churner accepts the offer
and stays. gamma is uncertain and follows a Beta(alpha, beta) distribution h(gamma). For each gamma the campaign
uses its profit-maximising threshold, so

    EMPC = integral over gamma in [0, 1] of  max_t P(t; gamma) h(gamma) d gamma.

P is linear in gamma for every ROC point, so max_t P is the upper envelope of a set of lines; the integral is
computed exactly, segment by segment, with the Beta CDF. The paper's default parameters are CLV = 200, d = 10,
f = 1, alpha = 6, beta = 14 (mean acceptance 0.3).

Only the ranking of the scores matters (EMPC is computed from the ROC curve), so calibration does not change it.
"""
import numpy as np
from scipy.stats import beta as beta_dist

PAPER_PARAMS = {"clv": 200.0, "d": 10.0, "f": 1.0, "alpha": 6.0, "beta": 14.0}


def roc_points(y, scores):
    """(F0, F1) after targeting customers in descending score order; tied scores enter together. Starts at (0, 0)."""
    y, s = np.asarray(y), np.asarray(scores, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last_of_group = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(y == 1)[last_of_group]
    fp = np.cumsum(y == 0)[last_of_group]
    n1, n0 = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    return np.r_[0.0, tp / n1], np.r_[0.0, fp / n0]


def _upper_envelope(a, b):
    """Lines y = a*x + b. Returns [(x_start, x_end, line_index)] covering [0, 1] for the upper envelope."""
    order = np.lexsort((b, a))  # slope ascending, intercept ascending within equal slopes
    hull = []
    for i in order:
        if hull and a[hull[-1]] == a[i]:
            hull.pop()  # same slope: the later one has the larger intercept
        while len(hull) >= 2:
            l1, l2 = hull[-2], hull[-1]
            # l2 is never on top if l3 overtakes l1 no later than l2 does
            if (b[l1] - b[i]) * (a[l2] - a[l1]) <= (b[l1] - b[l2]) * (a[i] - a[l1]):
                hull.pop()
            else:
                break
        hull.append(i)
    segs, start = [], 0.0
    for k, i in enumerate(hull):
        end = 1.0 if k == len(hull) - 1 else (b[i] - b[hull[k + 1]]) / (a[hull[k + 1]] - a[i])
        end = min(max(end, 0.0), 1.0)
        if end > start:
            segs.append((start, end, int(i)))
            start = end
    return segs


def empc(y, scores, clv=200.0, d=10.0, f=1.0, alpha=6.0, beta=14.0):
    """EMPC (expected profit per customer) and the expected fraction of customers targeted."""
    y = np.asarray(y)
    pi0 = float((y == 1).mean())
    pi1 = 1 - pi0
    delta, phi = d / clv, f / clv
    F0, F1 = roc_points(y, scores)
    slope = clv * (1 - delta) * pi0 * F0                      # coefficient of gamma
    icept = -clv * (phi * pi0 * F0 + (delta + phi) * pi1 * F1)
    mean = alpha / (alpha + beta)
    H = lambda g: beta_dist.cdf(g, alpha, beta)                # noqa: E731
    G = lambda g: beta_dist.cdf(g, alpha + 1, beta)            # E[gamma; gamma <= g] = mean * G(g)  # noqa: E731
    total, eta = 0.0, 0.0
    for g0, g1, i in _upper_envelope(slope, icept):
        mass = H(g1) - H(g0)
        total += icept[i] * mass + slope[i] * mean * (G(g1) - G(g0))
        eta += (pi0 * F0[i] + pi1 * F1[i]) * mass
    return float(total), float(eta)


def empc_numeric(y, scores, clv=200.0, d=10.0, f=1.0, alpha=6.0, beta=14.0, n=20001):
    """Brute-force check: max over ROC points on a fine gamma grid, integrated with the trapezoid rule."""
    y = np.asarray(y)
    pi0 = float((y == 1).mean())
    F0, F1 = roc_points(y, scores)
    g = np.linspace(0, 1, n)
    prof = clv * ((g[:, None] * (1 - d / clv) - f / clv) * pi0 * F0[None, :] - (d / clv + f / clv) * (1 - pi0) * F1[None, :])
    return float(np.trapezoid(prof.max(axis=1) * beta_dist.pdf(g, alpha, beta), g))
