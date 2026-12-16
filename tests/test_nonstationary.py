"""Tests for the corrected nonstationary MLE (wildfire_stats.fitting.nonstationary).

See docs/nonstationary_fitting_methods.md for the theory each test checks.
"""

import mpmath
import numpy as np
import pytest
import yaml
from scipy import integrate, stats

from wildfire_stats.fitting import nonstationary as ns

XMIN = 6.45


@pytest.fixture
def fast_de(isolated_config):
    """Smaller differential-evolution budgets so fits run in well under a second."""
    (isolated_config / "diff_evo.yaml").write_text(yaml.safe_dump({
        "main": {"strategy": "best1bin", "maxiter": 150, "popsize": 10, "polish": True,
                 "seed": 42, "updating": "deferred", "workers": 1, "init": "latinhypercube"},
        "bootstrap": {"maxiter": 80, "popsize": 8, "polish": False, "seed": None,
                      "updating": "deferred", "workers": 1},
    }))
    return isolated_config


def static_coef(family, *theta):
    """Full coefficient vector with zero slopes for natural-scale parameters ``theta``."""
    coef = []
    for pname, th in zip(ns.FAMILY_PARAMS[family], theta):
        coef += [float(ns.LINKS[ns.PARAM_LINK[pname]][1](th)), 0.0]
    return np.array(coef)


# ---------------------------------------------------------------------------
# Incomplete gamma
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("a", [-7.3, -2.5, -1.0, -0.5, -1e-8, 0.0, 0.3, 0.9])
@pytest.mark.parametrize("x", [1e-4, 0.0645, 0.5, 0.999, 1.0, 3.2, 25.0, 300.0])
def test_log_upper_gamma_matches_mpmath(a, x):
    expected = float(mpmath.log(mpmath.gammainc(a, x)))
    got = float(ns.log_upper_gamma(a, x))
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_scipy_gammaincc_is_nan_for_negative_shape():
    """Why the old TPL normaliser fails (report §3)."""
    from scipy.special import gammaincc

    assert np.isnan(gammaincc(-0.5, 1.0))


# ---------------------------------------------------------------------------
# Densities
# ---------------------------------------------------------------------------

DENSITY_CASES = [
    ("power_law", (1.8,)),
    ("power_law", (3.5,)),
    ("exponential", (0.05,)),
    ("truncated_power_law", (1.7, 0.002)),   # lambda*xmin < 1: recurrence branch
    ("truncated_power_law", (2.5, 0.5)),     # lambda*xmin > 1: continued fraction
    ("lognormal", (0.5, 2.0)),
    ("lognormal", (-3.0, 3.0)),              # most of the mass below xmin
    ("stretched_exponential", (0.05, 0.4)),
    ("weibull", (0.5, 15.0)),
    ("weibull", (1.5, 40.0)),
    ("generalized_pareto", (0.6, 15.0)),
    ("generalized_pareto", (-0.3, 20.0)),    # finite upper endpoint
    ("generalized_pareto", (1e-12, 10.0)),   # exponential limit
]


def _log_density(family, theta):
    coef = static_coef(family, *theta)

    def logf(x):
        d = ns.prepare_data(np.array([x]), np.array([0.0]), XMIN)
        return float(ns.loglik_terms(family, coef, d)[0])

    return logf


@pytest.mark.parametrize("family,theta", DENSITY_CASES)
def test_density_integrates_to_one(family, theta):
    logf = _log_density(family, theta)
    if family == "generalized_pareto" and theta[0] < 0:
        upper = XMIN + theta[1] / abs(theta[0])
        total, _ = integrate.quad(lambda x: np.exp(logf(x)), XMIN, upper, limit=200)
        assert logf(upper * 1.01) == -np.inf
    else:
        # x = xmin * e^u so heavy tails are integrable; by u = 700 every tail is negligible
        total, _ = integrate.quad(lambda u: np.exp(logf(XMIN * np.exp(u)) + np.log(XMIN) + u),
                                  0, 700, limit=1000, points=[1, 5, 20])
    assert total == pytest.approx(1.0, abs=1e-6)


def _sample(family, n, rng):
    """Draws above XMIN from each family (truncation by rejection)."""
    if family == "power_law":
        return XMIN * (1 - rng.random(n)) ** (-1 / (2.0 - 1))
    if family == "exponential":
        return XMIN + rng.exponential(30.0, n)
    if family == "truncated_power_law":
        out = []
        while len(out) < n:
            x = XMIN * (1 - rng.random(4 * n)) ** (-1 / (1.8 - 1))
            out.extend(x[rng.random(4 * n) < np.exp(-0.01 * (x - XMIN))])
        return np.array(out[:n])
    if family == "lognormal":
        x = np.exp(rng.normal(1.0, 1.5, 20 * n))
        return x[x >= XMIN][:n]
    if family in ("weibull", "stretched_exponential"):
        x = 10.0 * rng.weibull(0.6, 20 * n)
        return x[x >= XMIN][:n]
    if family == "generalized_pareto":
        return XMIN + stats.genpareto.rvs(0.4, scale=15.0, size=n, random_state=rng)
    raise ValueError(family)


@pytest.mark.parametrize("family", ns.FAMILIES)
def test_stationary_loglik_matches_wfpl(family):
    """With zero slopes the new likelihood equals wfpl's static likelihood (report §2)."""
    from wildfire_stats.fitting import powerlaw as wfpl

    rng = np.random.default_rng(11)
    data = _sample(family, 1500, rng)
    fit = wfpl.Fit(data, xmin=XMIN)
    dist = getattr(fit, family)
    theta = [dist.parameter1] + ([dist.parameter2] if dist.parameter2 is not None else [])
    expected = float(np.sum(dist.loglikelihoods(fit.data)))
    d = ns.prepare_data(fit.data, np.zeros(len(fit.data)), XMIN)
    got = float(ns.loglik(family, static_coef(family, *theta), d))
    assert got == pytest.approx(expected, rel=1e-6)


def test_nonfinite_term_makes_objective_infinite():
    """A fire outside the support is never silently dropped (report §4)."""
    x = np.array([10.0, 20.0, 500.0])  # 500 is beyond the endpoint xmin + 20/0.3
    d = ns.prepare_data(x, np.zeros(3), XMIN)
    coef = static_coef("generalized_pareto", -0.3, 20.0)
    assert ns.loglik("generalized_pareto", coef, d) == -np.inf
    obj = ns._Objective("generalized_pareto", d, np.array([1, 0, 1, 0], bool), coef[[0, 2]], 1e-3)
    assert obj(coef[[0, 2]]) == np.inf


def test_vectorized_objective_matches_scalar():
    rng = np.random.default_rng(2)
    x = _sample("lognormal", 300, rng)
    t = rng.uniform(-2, 2, 300)
    d = ns.prepare_data(x, t, XMIN)
    obj = ns._Objective("lognormal", d, np.ones(4, bool), np.array([1.0, np.log(1.5)]), 1e-3)
    pop = rng.normal([1.0, 0.1, np.log(1.5), -0.1], 0.2, size=(7, 4)).T  # (F, S)
    vec = obj(pop)
    assert vec.shape == (7,)
    np.testing.assert_allclose(vec, [obj(pop[:, i]) for i in range(7)])


# ---------------------------------------------------------------------------
# Fitting, bootstrap, summaries
# ---------------------------------------------------------------------------

def _trend_lognormal(n, mu_slope, rng, sigma=1.5):
    """Lognormal sizes above XMIN with mu(t) = 1 + mu_slope * t, t uniform in [-2, 2]."""
    xs, ts = [], []
    while len(xs) < n:
        t = rng.uniform(-2, 2, 10 * n)
        x = np.exp(rng.normal(1.0 + mu_slope * t, sigma))
        keep = x >= XMIN
        xs.extend(x[keep])
        ts.extend(t[keep])
    return np.array(xs[:n]), np.array(ts[:n])


def test_trend_is_recovered_and_flagged(fast_de):
    rng = np.random.default_rng(5)
    x, t = _trend_lognormal(2000, 0.3, rng)
    res = ns.fit_family("lognormal", x, t, xmin=XMIN, static_params={"mu": 1.0, "sigma": 1.5},
                        r_boot=15, seed=1, modes=["p1_only"])
    s = ns.natural_summary("lognormal", res["p1_only"], -2, 2)
    assert s["p1_trend_sig"] == 1
    assert abs(s["p1_trend"] - 0.3) < 4 * s["p1_trend_se"]
    assert np.isnan(s["p2_trend"]) and s["p2_trend_sig"] == 0


def test_bootstrap_resamples_size_year_pairs(fast_de, monkeypatch):
    rng = np.random.default_rng(6)
    x, t = _trend_lognormal(200, 0.0, rng)
    pairs = set(zip(x.round(10), t.round(10)))
    seen = []
    real = ns.prepare_data

    def spy(xx, tt, xmin):
        seen.append((np.asarray(xx), np.asarray(tt)))
        return real(xx, tt, xmin)

    monkeypatch.setattr(ns, "prepare_data", spy)
    ns.fit_family("lognormal", x, t, xmin=XMIN, r_boot=3, seed=0, modes=["both"])
    assert len(seen) == 1 + 3  # full sample + 3 replicates
    for xx, tt in seen[1:]:
        assert set(zip(xx.round(10), tt.round(10))) <= pairs


def test_power_law_fits_in_every_mode(fast_de):
    rng = np.random.default_rng(7)
    x = _sample("power_law", 400, rng)
    t = rng.uniform(-2, 2, 400)
    res = ns.fit_family("power_law", x, t, xmin=XMIN, r_boot=3, seed=0)
    assert set(res) == {"stationary", "both"}
    assert all(np.isfinite(r["loglik"]) for r in res.values())
    assert res["both"]["n_boot_ok"] == 3


def test_same_seed_same_result(fast_de):
    rng = np.random.default_rng(8)
    x, t = _trend_lognormal(300, 0.1, rng)
    kw = dict(xmin=XMIN, r_boot=3, seed=(42, 3, 1), modes=["both"])
    a = ns.fit_family("weibull", x, t, **kw)
    b = ns.fit_family("weibull", x, t, **kw)
    np.testing.assert_array_equal(a["both"]["coef"], b["both"]["coef"])
    np.testing.assert_array_equal(a["both"]["boot"], b["both"]["boot"])


def test_nonstationary_loglik_not_below_stationary(fast_de):
    """Warm start from the b = 0 fit keeps the nested comparison valid (report §8)."""
    rng = np.random.default_rng(9)
    x, t = _trend_lognormal(500, 0.0, rng)
    res = ns.fit_family("generalized_pareto", x, t, xmin=XMIN, r_boot=0, seed=0)
    for mode in ("both", "p1_only", "p2_only"):
        assert res[mode]["loglik"] >= res["stationary"]["loglik"] - 1e-2  # up to the tiny prior term


def test_natural_summary_chain_rule():
    coef = np.array([np.log(2.0), 0.1, 0.5, -0.2])  # weibull: k = e^a1, lambda = e^a2
    boot = coef + np.random.default_rng(0).normal(0, 0.01, (50, 4))
    res = {"coef": coef, "free": np.ones(4, bool), "boot": boot}
    s = ns.natural_summary("weibull", res, -2.0, 2.0)
    assert s["p1"] == pytest.approx(2.0)
    assert s["p1_trend"] == pytest.approx(2.0 * 0.1)
    assert s["p2_trend"] == pytest.approx(np.exp(0.5) * -0.2)
    assert s["p1_at_t_max"] == pytest.approx(np.exp(np.log(2.0) + 0.2))
    assert s["p1_trend_sig"] == 1 and s["p2_trend_sig"] == 1
    assert s["p1_name"] == "k" and s["p2_name"] == "lambda"


def test_intercept_centers_use_link_scale_and_fallback():
    c = ns.intercept_centers("lognormal", {"mu": -1.0, "sigma": 2.0})
    np.testing.assert_allclose(c, [-1.0, np.log(2.0)])  # mu stays on its own scale (report §6)
    c = ns.intercept_centers("power_law", {"alpha": 0.8})  # invalid -> fallback alpha = 2
    np.testing.assert_allclose(c, [0.0])
