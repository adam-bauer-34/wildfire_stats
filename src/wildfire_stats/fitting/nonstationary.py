"""Corrected nonstationary (time-varying) maximum-likelihood fits of fire-size distributions.

Used by the ``fit-mtbs-dataset`` command (``wildfire_stats.fitting.mtbs_pipeline``).
The theory, and how this differs from ``fits.analyze_time_varying_mle`` (which the
notebooks still use and which is left unchanged), is in
``docs/nonstationary_fitting_methods.md``. In short:

* every density is conditioned on ``x >= xmin`` (lognormal / Weibull were not);
* the truncated-power-law normaliser is correct and finite for alpha > 1;
* a non-finite log-density for any fire makes the parameter value infeasible
  (fires are never silently dropped from the likelihood);
* parameters are ``theta(t) = g(a + b t)`` with link functions instead of clipping;
* the weak prior is centred on the static estimate on the link scale, and the
  reported log-likelihood excludes it;
* the bootstrap resamples (size, year) pairs, with reproducible seeds.

Coefficient vectors are laid out as ``[a1, b1, a2, b2]`` (one-parameter
families: ``[a1, b1]``); ``t`` is the centred, decade-scaled year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import gammaincc, gammaln
from scipy.stats import norm

from wildfire_stats.config import load_diff_evo, load_yaml, resolve

# ---------------------------------------------------------------------------
# Families, parameters and link functions
# ---------------------------------------------------------------------------

# Parameter names follow wfpl (parameter1_name / parameter2_name).
FAMILY_PARAMS = {
    "power_law": ("alpha",),
    "exponential": ("lambda",),
    "truncated_power_law": ("alpha", "lambda"),
    "lognormal": ("mu", "sigma"),
    "stretched_exponential": ("lambda", "beta"),
    "weibull": ("k", "lambda"),
    "generalized_pareto": ("xi", "sigma"),
}
FAMILIES = tuple(FAMILY_PARAMS)


def _identity(eta):
    return eta


def _ones(eta):
    return np.ones_like(np.asarray(eta, dtype=float))


def _one_plus_exp(eta):
    return 1.0 + np.exp(eta)


def _log_minus_one(theta):
    return np.log(theta - 1.0)


# link name -> (g, g^{-1}, g'), and the valid natural-scale range check
LINKS = {
    "identity": (_identity, _identity, _ones),
    "log": (np.exp, np.log, np.exp),
    "log_m1": (_one_plus_exp, _log_minus_one, np.exp),  # alpha = 1 + exp(eta) > 1
}
LINK_VALID = {
    "identity": lambda th: np.isfinite(th),
    "log": lambda th: np.isfinite(th) and th > 0,
    "log_m1": lambda th: np.isfinite(th) and th > 1,
}
PARAM_LINK = {
    "alpha": "log_m1",
    "lambda": "log",
    "sigma": "log",
    "k": "log",
    "beta": "log",
    "mu": "identity",
    "xi": "identity",
}

# Which coefficients are free in each model; the others are held at 0 (slopes only).
MODES_2P = {
    "stationary": (True, False, True, False),
    "both": (True, True, True, True),
    "p1_only": (True, True, True, False),
    "p2_only": (True, False, True, True),
}
# For one-parameter families "both" means "all of the family's parameters vary".
MODES_1P = {
    "stationary": (True, False),
    "both": (True, True),
}


def family_modes(family: str) -> dict:
    """Mode name -> free-coefficient mask for ``family``."""
    return MODES_2P if len(FAMILY_PARAMS[family]) == 2 else MODES_1P


def load_nonstationary_config() -> dict:
    return load_yaml("nonstationary.yaml")


# ---------------------------------------------------------------------------
# Upper incomplete gamma function for any real shape
# ---------------------------------------------------------------------------


def log_upper_gamma(a, x):
    """``log Γ(a, x) = log ∫_x^∞ u^(a-1) e^(-u) du`` for real ``a`` (any sign), ``x > 0``.

    SciPy's ``gammaincc`` only covers ``a > 0``; the truncated power law needs
    ``a = 1 - alpha < 0``. For ``x >= 1`` this uses the continued fraction for
    Γ(a, x) (modified Lentz), which converges for every real ``a``. For ``x < 1``
    it starts from Γ(a + m, x) with ``a + m`` in [0, 1) and steps down with the
    recurrence Γ(s-1, x) = (Γ(s, x) - x^(s-1) e^(-x)) / (s-1), written in the
    scaled form G(s) = Γ(s, x) x^(-s) e^x so nothing overflows.
    """
    a, x = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(x, dtype=float))
    out = np.full(a.shape, np.nan)
    ok = np.isfinite(a) & np.isfinite(x) & (x > 0)
    big = ok & (x >= 1.0)
    small = ok & (x < 1.0)
    with np.errstate(all="ignore"):
        if big.any():
            out[big] = _log_ugamma_cf(a[big], x[big])
        if small.any():
            out[small] = _log_ugamma_small_x(a[small], x[small])
    return out


def _log_ugamma_cf(a, x, max_iter=2000, eps=1e-15):
    """Continued fraction for Γ(a, x) (Numerical Recipes §6.2, ``gcf``), vectorized."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = np.full_like(x, 1.0 / tiny)
    d = 1.0 / np.where(np.abs(b) < tiny, tiny, b)
    h = d.copy()
    active = np.ones(x.shape, dtype=bool)
    for i in range(1, max_iter + 1):
        an = -i * (i - a)
        b = b + 2.0
        d = an * d + b
        d = np.where(np.abs(d) < tiny, tiny, d)
        c = b + an / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        delta = d * c
        h = np.where(active, h * delta, h)
        active &= np.abs(delta - 1.0) > eps
        if not active.any():
            break
    return a * np.log(x) - x + np.log(h)


_POLE_TOL = 1e-6


def _log_ugamma_small_x(a, x):
    """log Γ(a, x) for 0 < x < 1.

    ``a > 0``: SciPy. ``a < 0``: start from G(s) = Γ(s, x) x^(-s) e^x at
    s = a + ceil(-a) in (0, 1) and step down with G(s-1) = (1 - x G(s)) / (1 - s).
    Within ``_POLE_TOL`` of a non-positive integer (the poles of Γ(a), where both
    routes lose precision) the rare affected values are computed with mpmath.
    """
    out = np.empty_like(a)
    near_pole = (np.abs(a - np.round(a)) < _POLE_TOL) & (np.round(a) <= 0)
    pos = (a > 0) & ~near_pole
    neg = (a < 0) & ~near_pole
    if pos.any():
        out[pos] = np.log(gammaincc(a[pos], x[pos])) + gammaln(a[pos])
    if neg.any():
        an, xn = a[neg], x[neg]
        m = np.ceil(-an)
        s = an + m  # in (_POLE_TOL, 1 - _POLE_TOL)
        G = gammaincc(s, xn) * np.exp(gammaln(s) + xn - s * np.log(xn))
        steps = m.astype(int)
        for k in range(int(steps.max())):
            go = k < steps
            G = np.where(go, (1.0 - xn * G) / (1.0 - s), G)
            s = np.where(go, s - 1.0, s)
        out[neg] = np.log(G) + an * np.log(xn) - xn
    if near_pole.any():
        import mpmath

        out[near_pole] = [
            float(mpmath.log(mpmath.gammainc(float(ai), float(xi))))
            for ai, xi in zip(a[near_pole], x[near_pole])
        ]
    return out


# ---------------------------------------------------------------------------
# Log-densities, all normalised over [xmin, inf)
# ---------------------------------------------------------------------------


@dataclass
class _Data:
    """Fire sizes and times prepared for fast evaluation (normalisers per unique year)."""

    x: np.ndarray
    logx: np.ndarray
    inv: np.ndarray       # index of each fire's year in t_u
    t_u: np.ndarray       # unique centred times
    xmin: float

    @property
    def logxmin(self):
        return np.log(self.xmin)


def prepare_data(x, t, xmin) -> _Data:
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    if x.shape != t.shape:
        raise ValueError("x and t must have the same shape")
    t_u, inv = np.unique(t, return_inverse=True)
    return _Data(x=x, logx=np.log(x), inv=inv, t_u=t_u, xmin=float(xmin))


# Each function takes per-unique-year parameters of shape (S, U) and returns the
# per-fire log-density, shape (S, n), where S is the number of parameter vectors
# evaluated at once (the DE population) and n the number of fires.

def _ll_power_law(d, alpha_u, _):
    alpha = alpha_u[:, d.inv]
    return np.log(alpha - 1.0) - d.logxmin - alpha * (d.logx - d.logxmin)


def _ll_exponential(d, lam_u, _):
    lam = lam_u[:, d.inv]
    return np.log(lam) - lam * (d.x - d.xmin)


def _ll_truncated_power_law(d, alpha_u, lam_u):
    # f(x) = x^-alpha e^(-lambda x) / C,  C = lambda^(alpha-1) Γ(1-alpha, lambda xmin)
    log_c = (alpha_u - 1.0) * np.log(lam_u) + log_upper_gamma(1.0 - alpha_u, lam_u * d.xmin)
    alpha, lam = alpha_u[:, d.inv], lam_u[:, d.inv]
    return -alpha * d.logx - lam * d.x - log_c[:, d.inv]


def _ll_lognormal(d, mu_u, sig_u):
    log_sf = norm.logsf((d.logxmin - mu_u) / sig_u)
    mu, sig = mu_u[:, d.inv], sig_u[:, d.inv]
    return (
        -d.logx - np.log(sig) - 0.5 * np.log(2.0 * np.pi)
        - 0.5 * ((d.logx - mu) / sig) ** 2
        - log_sf[:, d.inv]
    )


def _ll_stretched_exponential(d, lam_u, beta_u):
    # wfpl form: beta lambda (lambda x)^(beta-1) exp[(lambda xmin)^beta - (lambda x)^beta]
    loglam_u = np.log(lam_u)
    at_xmin = np.exp(beta_u * (loglam_u + d.logxmin))
    loglam, beta = loglam_u[:, d.inv], beta_u[:, d.inv]
    log_lx = loglam + d.logx
    return np.log(beta) + loglam + (beta - 1.0) * log_lx + at_xmin[:, d.inv] - np.exp(beta * log_lx)


def _ll_weibull(d, k_u, lam_u):
    loglam_u = np.log(lam_u)
    at_xmin = np.exp(k_u * (d.logxmin - loglam_u))  # -log S(xmin) = (xmin/lambda)^k
    k, loglam = k_u[:, d.inv], loglam_u[:, d.inv]
    log_ratio = d.logx - loglam
    return np.log(k) - loglam + (k - 1.0) * log_ratio - np.exp(k * log_ratio) + at_xmin[:, d.inv]


def _ll_generalized_pareto(d, xi_u, sig_u):
    xi, sig = xi_u[:, d.inv], sig_u[:, d.inv]
    y = d.x - d.xmin
    z = xi * y / sig
    near0 = np.abs(xi) < 1e-9
    safe_xi = np.where(near0, 1.0, xi)
    in_support = 1.0 + z > 0
    general = -np.log(sig) - (1.0 / safe_xi + 1.0) * np.log1p(np.where(in_support, z, 0.0))
    general = np.where(in_support, general, -np.inf)
    exponential_limit = -np.log(sig) - y / sig
    return np.where(near0, exponential_limit, general)


LOGLIK_TERMS = {
    "power_law": _ll_power_law,
    "exponential": _ll_exponential,
    "truncated_power_law": _ll_truncated_power_law,
    "lognormal": _ll_lognormal,
    "stretched_exponential": _ll_stretched_exponential,
    "weibull": _ll_weibull,
    "generalized_pareto": _ll_generalized_pareto,
}


def theta_at(family: str, coef, t):
    """Natural-scale parameters ``g(a + b t)`` for coefficient vector(s) ``coef``.

    ``coef`` has shape (P,) or (P, S); returns a list (one per parameter) of
    arrays with shape ``(S, len(t))`` (S = 1 for a 1-D ``coef``).
    """
    coef = np.asarray(coef, dtype=float)
    if coef.ndim == 1:
        coef = coef[:, None]
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = []
    for j, pname in enumerate(FAMILY_PARAMS[family]):
        g = LINKS[PARAM_LINK[pname]][0]
        a = coef[2 * j][:, None]
        b = coef[2 * j + 1][:, None]
        out.append(g(a + b * t[None, :]))
    return out


def loglik_terms(family: str, coef, data: _Data) -> np.ndarray:
    """Per-fire log-densities, shape (S, n) (or (n,) for a 1-D ``coef``)."""
    one = np.ndim(coef) == 1
    thetas = theta_at(family, coef, data.t_u)
    th2 = thetas[1] if len(thetas) > 1 else None
    with np.errstate(all="ignore"):
        terms = LOGLIK_TERMS[family](data, thetas[0], th2)
    return terms[0] if one else terms


def loglik(family: str, coef, data: _Data):
    """Total log-likelihood; ``-inf`` if any fire's log-density is non-finite."""
    terms = np.atleast_2d(loglik_terms(family, coef, data))
    with np.errstate(all="ignore"):
        total = terms.sum(axis=1)
    total[~np.isfinite(total)] = -np.inf
    return total[0] if np.ndim(coef) == 1 else total


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


def intercept_centers(family: str, static_params: dict | None = None, cfg: dict | None = None) -> np.ndarray:
    """Link-scale centre ``g^{-1}(theta_static)`` for each parameter (fallback if invalid)."""
    cfg = load_nonstationary_config() if cfg is None else cfg
    static_params = static_params or {}
    centers = []
    for pname in FAMILY_PARAMS[family]:
        link = PARAM_LINK[pname]
        val = static_params.get(pname)
        try:
            val = float(val)
        except (TypeError, ValueError):
            val = np.nan
        if not LINK_VALID[link](val):
            val = float(cfg["fallback_values"][family][pname])
        centers.append(float(LINKS[link][1](val)))
    return np.array(centers)


def coefficient_bounds(family: str, centers, cfg: dict | None = None) -> np.ndarray:
    """(P, 2) search box on the link scale for the full coefficient vector."""
    cfg = load_nonstationary_config() if cfg is None else cfg
    rows = []
    for j, pname in enumerate(FAMILY_PARAMS[family]):
        hw = float(cfg["intercept_halfwidth"][pname])
        rows.append((centers[j] - hw, centers[j] + hw))
        rows.append(tuple(float(v) for v in cfg["slope_bounds"]))
    return np.array(rows, dtype=float)


class _Objective:
    """Penalised negative log-likelihood over the free coefficients (DE-vectorized)."""

    def __init__(self, family, data, free_mask, centers, prior_weight):
        self.family = family
        self.data = data
        self.free_idx = np.flatnonzero(free_mask)
        self.n_coef = len(free_mask)
        self.int_idx = np.arange(0, self.n_coef, 2)
        self.centers = np.asarray(centers, dtype=float)
        self.prior_weight = float(prior_weight)

    def full(self, free):
        """Free values (F,) or (F, S) -> full coefficients (P, S); fixed slopes are 0."""
        free = np.asarray(free, dtype=float)
        if free.ndim == 1:
            free = free[:, None]
        full = np.zeros((self.n_coef, free.shape[1]))
        full[self.free_idx] = free
        return full

    def __call__(self, free):
        one = np.ndim(free) == 1
        full = self.full(free)
        ll = loglik(self.family, full, self.data)
        penalty = self.prior_weight * np.sum((full[self.int_idx] - self.centers[:, None]) ** 2, axis=0)
        obj = np.where(np.isfinite(ll), -ll + penalty, np.inf)
        return float(obj[0]) if one else obj


def _de_kwargs(section: str) -> dict:
    kw = dict(load_diff_evo()[section])
    kw.pop("seed", None)      # seeds come from SeedSequence (see fit_family)
    kw.pop("workers", None)   # vectorized evaluation instead
    kw["updating"] = "deferred"
    return kw


def fit_model(family, data, mode, centers, bounds, de_kwargs, seed, x0_full=None, prior_weight=None):
    """One maximum-likelihood fit of ``family`` in ``mode`` (no bootstrap).

    Returns dict with ``coef`` (full vector), ``free`` (mask), ``k`` (free count),
    ``loglik`` (data log-likelihood, no prior), ``converged`` and ``at_bound``.
    """
    prior_weight = resolve(prior_weight, "prior_weight")
    free_mask = np.array(family_modes(family)[mode], dtype=bool)
    obj = _Objective(family, data, free_mask, centers, prior_weight)
    free_bounds = bounds[free_mask]
    x0 = None
    if x0_full is not None:
        x0 = np.clip(np.asarray(x0_full, dtype=float)[free_mask], free_bounds[:, 0], free_bounds[:, 1])
        if not np.isfinite(obj(x0)):
            x0 = None
    with np.errstate(all="ignore"):  # polish gradients next to infeasible (inf) regions
        res = differential_evolution(
            obj, bounds=[tuple(b) for b in free_bounds], x0=x0, seed=seed, vectorized=True, **de_kwargs
        )
    coef = obj.full(res.x)[:, 0]
    ll = float(loglik(family, coef, data))
    width = free_bounds[:, 1] - free_bounds[:, 0]
    at_bound = bool(np.any((res.x - free_bounds[:, 0] < 1e-3 * width) | (free_bounds[:, 1] - res.x < 1e-3 * width)))
    return {
        "mode": mode,
        "coef": coef,
        "free": free_mask,
        "k": int(free_mask.sum()),
        "loglik": ll,
        "converged": bool(res.success) and np.isfinite(ll),
        "at_bound": at_bound,
    }


def fit_family(
    family: str,
    x,
    t,
    xmin=None,
    static_params: dict | None = None,
    r_boot=None,
    seed=None,
    prior_weight=None,
    modes=None,
    cfg: dict | None = None,
) -> dict:
    """Stationary (b = 0) and nonstationary fits of one family, with pairs bootstrap.

    Args:
        family: One of ``FAMILIES``.
        x: Fire sizes (all >= ``xmin``).
        t: Centred, decade-scaled years, same length as ``x``.
        xmin: Truncation point (default ``min_fire``).
        static_params: Natural-scale static estimates (e.g. ``{"mu": 1.2, "sigma": 2.0}``),
            used as the prior centre and the middle of the search box.
        r_boot: Bootstrap replicates per nonstationary model (default ``timevary_R_boot``).
            The stationary model is fit once (it only provides the LR-test baseline).
        seed: int or tuple of ints for ``numpy.random.SeedSequence``. The same seed gives
            the same result regardless of process / parallelism.
        prior_weight: Weak-prior weight (default ``prior_weight``).
        modes: Subset of ``family_modes(family)`` (``"stationary"`` is always fit).

    Returns:
        ``{mode: result}``; nonstationary results also carry ``boot`` (n_ok, P) and
        ``n_boot_ok``.
    """
    xmin = resolve(xmin, "min_fire")
    r_boot = resolve(r_boot, "timevary_R_boot")
    prior_weight = resolve(prior_weight, "prior_weight")
    seed = resolve(seed, "random_seed")
    cfg = load_nonstationary_config() if cfg is None else cfg

    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    keep = x >= xmin
    x, t = x[keep], t[keep]
    n = len(x)
    data = prepare_data(x, t, xmin)

    centers = intercept_centers(family, static_params, cfg)
    bounds = coefficient_bounds(family, centers, cfg)
    main_kw, boot_kw = _de_kwargs("main"), _de_kwargs("bootstrap")

    all_modes = list(family_modes(family))
    modes = all_modes if modes is None else ["stationary"] + [m for m in modes if m in all_modes and m != "stationary"]
    children = np.random.SeedSequence(seed).spawn(len(all_modes))
    mode_seed = dict(zip(all_modes, children))

    out = {}
    rng0 = np.random.default_rng(mode_seed["stationary"])
    stat = fit_model(family, data, "stationary", centers, bounds, main_kw,
                     seed=int(rng0.integers(2**32 - 1)), prior_weight=prior_weight)
    stat["boot"] = np.empty((0, len(bounds)))
    stat["n_boot_ok"] = 0
    out["stationary"] = stat

    for mode in modes:
        if mode == "stationary":
            continue
        rng = np.random.default_rng(mode_seed[mode])
        res = fit_model(family, data, mode, centers, bounds, main_kw,
                        seed=int(rng.integers(2**32 - 1)), x0_full=stat["coef"],
                        prior_weight=prior_weight)
        boot = []
        for _ in range(r_boot):
            idx = rng.integers(0, n, n)                 # resample (size, year) pairs together
            data_b = prepare_data(x[idx], t[idx], xmin)
            de_seed = int(rng.integers(2**32 - 1))
            try:
                rb = fit_model(family, data_b, mode, centers, bounds, boot_kw,
                               seed=de_seed, x0_full=res["coef"], prior_weight=prior_weight)
            except Exception:
                continue
            if np.isfinite(rb["loglik"]):
                boot.append(rb["coef"])
        res["boot"] = np.array(boot) if boot else np.empty((0, len(bounds)))
        res["n_boot_ok"] = len(boot)
        out[mode] = res
    return out


# ---------------------------------------------------------------------------
# Natural-scale summaries
# ---------------------------------------------------------------------------


def natural_summary(family: str, result: dict, t_min: float, t_max: float, z=None) -> dict:
    """Parameters at the mean year, per-decade trends, SEs, CIs and 0/1 trend flags.

    For parameter j: ``p{j} = g(a)``, ``p{j}_trend = g'(a) b`` (per trend unit, at the
    mean year), SEs from the bootstrap replicates (ddof=1), ``ci = est ± z·se``,
    ``p{j}_trend_sig = 1`` if the trend CI excludes 0, and ``p{j}_at_t_min/max`` =
    ``g(a + b t)`` at the ends of the record.
    """
    z = resolve(z, "ci_z")
    coef = np.asarray(result["coef"], dtype=float)
    free = np.asarray(result["free"], dtype=bool)
    boot = np.asarray(result.get("boot", np.empty((0, len(coef)))), dtype=float)
    out = {}
    for j, pname in enumerate(FAMILY_PARAMS[family], start=1):
        g, _, dg = LINKS[PARAM_LINK[pname]]
        ia, ib = 2 * (j - 1), 2 * (j - 1) + 1
        a, b = coef[ia], coef[ib]
        varies = bool(free[ib])
        p = float(g(a))
        trend = float(dg(a) * b) if varies else np.nan
        p_se = trend_se = np.nan
        if len(boot) >= 2:
            ba, bb = boot[:, ia], boot[:, ib]
            p_se = float(np.std(g(ba), ddof=1))
            if varies:
                trend_se = float(np.std(dg(ba) * bb, ddof=1))
        tr_lo, tr_hi = trend - z * trend_se, trend + z * trend_se
        sig = int(varies and np.isfinite(trend_se) and (tr_lo > 0 or tr_hi < 0))
        out.update({
            f"p{j}_name": pname,
            f"p{j}": p,
            f"p{j}_se": p_se,
            f"p{j}_ci_lo": p - z * p_se,
            f"p{j}_ci_hi": p + z * p_se,
            f"p{j}_trend": trend,
            f"p{j}_trend_se": trend_se,
            f"p{j}_trend_ci_lo": tr_lo,
            f"p{j}_trend_ci_hi": tr_hi,
            f"p{j}_trend_sig": sig,
            f"p{j}_at_t_min": float(g(a + b * t_min)),
            f"p{j}_at_t_max": float(g(a + b * t_max)),
        })
    return out
