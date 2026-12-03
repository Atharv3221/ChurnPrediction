"""EMPC (Verbraken, Verbeke & Baesens, 2013) on examples that can be checked by hand."""
import numpy as np
import pytest

from churn.cost.empc import PAPER_PARAMS, empc, empc_numeric, roc_points


def test_roc_points_with_ties():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.5, 0.5, 0.1])          # the two 0.5 scores must enter together
    F0, F1 = roc_points(y, s)
    assert F0.tolist() == [0.0, 0.5, 1.0, 1.0]
    assert F1.tolist() == [0.0, 0.0, 0.5, 1.0]


def test_empc_hand_example_uniform_gamma():
    # One churner (score 0.9) and one non-churner (0.1): pi0 = pi1 = 0.5. CLV = 200, d = 10, f = 1,
    # so delta = 0.05, phi = 0.005. ROC points and profit lines P(gamma):
    #   target nobody      (F0, F1) = (0, 0):  0
    #   target the churner (1, 0):  200 * (0.95 gamma - 0.005) * 0.5 = 95 gamma - 0.5
    #   target both        (1, 1):  95 gamma - 0.5 - 200 * 0.055 * 0.5 = 95 gamma - 6   (never best)
    # Envelope: 0 for gamma < 1/190, else 95 gamma - 0.5. With gamma ~ Beta(1, 1) = Uniform(0, 1):
    #   EMPC = int_{1/190}^1 (95 g - 0.5) dg = 47.5 (1 - 1/190^2) - 0.5 (1 - 1/190) = 47.00131579...
    # Expected fraction targeted = P(gamma > 1/190) * 0.5 = (189/190) * 0.5.
    y, s = np.array([1, 0]), np.array([0.9, 0.1])
    value, eta = empc(y, s, clv=200, d=10, f=1, alpha=1, beta=1)
    expected = 47.5 * (1 - 1 / 190 ** 2) - 0.5 * (1 - 1 / 190)
    assert value == pytest.approx(expected, abs=1e-9)
    assert value == pytest.approx(47.0013158, abs=1e-6)
    assert eta == pytest.approx(0.5 * 189 / 190)


def test_empc_uninformative_scores():
    from scipy.integrate import quad
    from scipy.stats import beta

    # All scores equal: the only ROC points are "nobody" (profit 0) and "everyone".
    # 1% churners, paper defaults: everyone = 200*(0.95g - 0.005)*0.01 - 200*0.055*0.99 = 1.9g - 10.9 < 0 -> EMPC 0.
    y = np.r_[np.ones(1), np.zeros(99)]
    assert empc(y, np.full(100, 0.5), **PAPER_PARAMS) == (0.0, 0.0)
    # 10% churners: everyone = 19g - 0.1 - 9.9 = 19g - 10, positive only for g > 10/19.
    y = np.r_[np.ones(10), np.zeros(90)]
    value, eta = empc(y, np.full(100, 0.5), **PAPER_PARAMS)
    ref = quad(lambda g: (19 * g - 10) * beta.pdf(g, 6, 14), 10 / 19, 1)[0]
    assert value == pytest.approx(ref, rel=1e-9)
    assert eta == pytest.approx(1 - beta.cdf(10 / 19, 6, 14))  # targets everyone exactly when g > 10/19


@pytest.mark.parametrize("seed", [0, 1])
def test_empc_exact_matches_numeric_integration(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 400)
    s = y * 0.8 + rng.random(400)                # informative scores
    exact, _ = empc(y, s, **PAPER_PARAMS)
    assert exact == pytest.approx(empc_numeric(y, s, **PAPER_PARAMS), rel=1e-4)
    assert exact > 0
