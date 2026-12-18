"""Diagnostics for ``fit-mtbs-dataset`` results: Q–Q plots and CCDFs of each group's
fire sizes against the fitted distributions (stationary and nonstationary), and bar
charts comparing the fitted distributions within each group.

Model quantiles and CCDFs come from the log-densities in ``fitting.nonstationary``
(each normalised over ``[xmin, inf)``), evaluated at coefficients rebuilt from the
fits CSV. Those densities use wfpl's parameterisation
(``tests/test_nonstationary.py::test_stationary_loglik_matches_wfpl``). The
``*_excess`` families have no density there and are not drawn in those figures.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from wildfire_stats import config as cfg
from wildfire_stats.data import io as dio
from wildfire_stats.fitting import mtbs_pipeline as mp
from wildfire_stats.fitting import nonstationary as ns
from wildfire_stats.plotting.presets import finish_fig, slugify

# One colour per family, from the Okabe–Ito colours of plotting.presets (no yellow:
# 1.3:1 on white is too faint for a line). Every pair stays distinguishable under
# simulated protan/deutan vision (OKLab Delta E >= 9.6) and normal vision (>= 15.6).
# The stretched exponential is not listed: the fitting pipeline no longer fits it.
FAMILY_STYLE = {
    "truncated_power_law": {"color": "#000000", "marker": "o", "label": "Truncated power law"},
    "generalized_pareto": {"color": "#0072B2", "marker": "s", "label": "Generalized Pareto"},
    "lognormal": {"color": "#D55E00", "marker": "^", "label": "Lognormal"},
    "weibull": {"color": "#E69F00", "marker": "D", "label": "Weibull"},
    "power_law": {"color": "#56B4E9", "marker": "P", "label": "Power law"},
    "exponential": {"color": "#CC79A7", "marker": "X", "label": "Exponential"},
}
# The CCDF figure draws the data in black, so the truncated power law there is Paul
# Tol's indigo instead: OKLab Delta E >= 17 from every other family and from black
# under normal, protan, deutan and tritan vision (Okabe–Ito green was 7.6 from the
# exponential under deutan). The other families keep their Q–Q colours.
CCDF_FAMILY_STYLE = {
    **FAMILY_STYLE,
    "truncated_power_law": {**FAMILY_STYLE["truncated_power_law"], "color": "#332288"},
}
EMPIRICAL_COLOR = "black"
REFERENCE_COLOR = "0.55"  # 1:1 line: thin, light and solid, so it reads apart from every model line
PANEL_TITLE_SIZE = 14  # panel titles and letters in every grid figure

# Line style per model in the Q–Q and CCDF figures: colour is the family, opacity the AIC weight.
MODEL_LINESTYLE = {
    "stationary": "-",
    "ns_both": (0, (6, 2)),          # dashed
    "ns_p1": (0, (6, 2, 1.5, 2)),    # dash-dot
    "ns_p2": (0, (1.5, 1.5)),        # dotted
}
# opacity = floor + (1 - floor) * AIC weight: proportional to the weight, but the
# faintest line drawn (weight just above min_weight) stays visible.
WEIGHT_ALPHA_FLOOR = 0.15
LEGEND_HEADERS = ("Data", "Distribution", "Model", "AIC weight")  # bold section titles in those legends

# Datasets with classified fits: name -> (classified-fire loader, fits-file prefix).
DATASETS = {
    "MTBS": (mp.load_classified_mtbs, dio.mtbs_tag),
}


# ---------------------------------------------------------------- model distributions


def _static_coef(family, p1, p2=None):
    """Natural-scale parameters -> ``nonstationary`` coefficient vector with zero slopes."""
    coef = []
    for pname, val in zip(ns.FAMILY_PARAMS[family], (p1, p2)):
        coef += [float(ns.LINKS[ns.PARAM_LINK[pname]][1](val)), 0.0]
    return np.array(coef)


def _coef_from_row(row):
    """Coefficients ``(a1, b1[, a2, b2])`` of one fits-table row, with parameter j = g(a_j + b_j t).

    The table stores ``p{j} = g(a_j)`` and ``p{j}_trend = g'(a_j) b_j``
    (``nonstationary.natural_summary``); a missing trend (stationary rows, parameters
    held fixed) means ``b_j = 0``.
    """
    coef = []
    for j, pname in enumerate(ns.FAMILY_PARAMS[row.distribution], start=1):
        g_inv, dg = ns.LINKS[ns.PARAM_LINK[pname]][1:]
        a = float(g_inv(getattr(row, f"p{j}")))
        trend = getattr(row, f"p{j}_trend", np.nan)
        coef += [a, float(trend / dg(a)) if pd.notna(trend) else 0.0]
    return np.array(coef)


def _log_density(family, coef, x, t, xmin):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return ns.loglik_terms(family, coef, ns.prepare_data(x, np.full_like(x, t), xmin))


def _grid_top(family, coef, t, xmin, tail_tol, max_decades):
    """First decade above ``xmin`` where ``x f(x) < tail_tol`` (or the density stops being finite)."""
    hi = 10.0 * xmin
    while hi < xmin * 10.0**max_decades:
        lf = _log_density(family, coef, hi, t, xmin)[0]
        if not np.isfinite(lf) or lf + np.log(hi) < np.log(tail_tol):
            break
        hi *= 10.0
    return hi


def _survival(family, coef, t, u, xmin):
    """Survival function at the log-grid nodes ``u`` at time ``t``, normalised; None if no valid density.

    Integrates the density from the top down; each grid cell uses a log-linear rule,
    which is exact for power-law tails.
    """
    lg = _log_density(family, coef, np.exp(u), t, xmin) + u  # log of the integrand f(x) x, in u = log x
    a, b, h = lg[:-1], lg[1:], u[1] - u[0]
    with np.errstate(all="ignore"):
        d = a - b
        cell = np.where(np.abs(d) > 1e-12, h * np.exp(a) * -np.expm1(-d) / d, h * np.exp(a))
    cell = np.where(np.isfinite(cell), cell, 0.0)  # e.g. beyond a GPD endpoint (xi < 0)
    surv = np.append(np.cumsum(cell[::-1])[::-1], 0.0)  # mass above each grid node
    total = surv[0]
    if not np.isfinite(total) or total <= 0:
        return None
    if abs(total - 1.0) > 1e-3:
        warnings.warn(f"{family} density integrates to {total:.4f} on [xmin, {np.exp(u[-1]):.3g}] "
                      f"at t = {t:g}; check its parameters")
    return surv / total


def mixture_survival(family, coef, t, xmin, n_grid=4000, tail_tol=1e-12, max_decades=30):
    """CCDF ``P(X >= x | X >= xmin)`` of a fitted model over fire times ``t``, on a log grid.

    Under a nonstationary model each fire comes from the distribution of its year,
    so the model's distribution for the pooled sample is the mixture
    ``S(x) = (1/n) sum_i S(x; theta(t_i))``. With zero slopes (a stationary fit) the
    mixture is the fitted distribution itself.

    S is built by integrating the density from the top down. The grid runs from
    ``xmin`` until ``x f(x) < tail_tol`` at every time, so the mass left above it is
    negligible.

    Args:
        family (str): One of ``nonstationary.FAMILIES``.
        coef (array): Coefficients ``(a1, b1[, a2, b2])``; parameter j = g(a_j + b_j t).
        t (float | array): Fire times on the fit's trend scale, one per fire (or one scalar).
        xmin (float): Truncation point of the fit.

    Returns:
        ``(x, S)`` arrays of length ``n_grid`` (``S`` decreasing from 1 to 0), or None
        if the coefficients give no valid density at some time.
    """
    t_u, counts = np.unique(np.atleast_1d(np.asarray(t, dtype=float)), return_counts=True)
    hi = max(_grid_top(family, coef, tu, xmin, tail_tol, max_decades) for tu in t_u)
    u = np.linspace(np.log(xmin), np.log(hi), n_grid)
    surv = np.zeros(n_grid)
    for tu, c in zip(t_u, counts):
        s_t = _survival(family, coef, tu, u, xmin)
        if s_t is None:
            return None
        surv += c * s_t
    return np.exp(u), surv / counts.sum()


def mixture_quantiles(family, coef, t, xmin, n, n_grid=4000, tail_tol=1e-12, max_decades=30):
    """Quantiles at Hazen positions ``(i - 0.5)/n`` of ``mixture_survival``.

    They compare directly with the sorted fire sizes (a Q–Q plot); see
    ``mixture_survival`` for the arguments.

    Returns:
        np.ndarray: ``n`` ascending quantiles, matching ``np.sort(data)``; all NaN
        if the coefficients give no valid density at some time.
    """
    curve = mixture_survival(family, coef, t, xmin, n_grid, tail_tol, max_decades)
    if curve is None:
        return np.full(n, np.nan)
    x, surv = curve
    s = (np.arange(n, 0, -1) - 0.5) / n  # 1 - p_i, so the upper tail stays precise
    pos = surv > 0
    return np.exp(np.interp(-np.log(s), -np.log(surv[pos]), np.log(x[pos])))


def model_quantiles(family, p1, p2, xmin, n, n_grid=4000, tail_tol=1e-12, max_decades=30):
    """Quantiles of a stationary fit with natural-scale ``p1``, ``p2`` (``p2`` unused for one-parameter families).

    ``mixture_quantiles`` with zero slopes; see there for the method and returns.
    """
    return mixture_quantiles(family, _static_coef(family, p1, p2), 0.0, xmin, n, n_grid, tail_tol, max_decades)


# ---------------------------------------------------------------- per-group model figures (Q–Q, CCDF)


def _weight_alpha(w):
    return WEIGHT_ALPHA_FLOOR + (1.0 - WEIGHT_ALPHA_FLOOR) * float(np.clip(w, 0.0, 1.0))


def _fit_samples(dataset, classification, grouping, groups, min_fire, min_fire_count, region,
                 models, min_weight, fits, classified):
    """Inputs of ``plot_fit_qq`` and ``plot_fit_ccdf``.

    Reads the fits CSV (unless ``fits``) and the classified fire table (unless
    ``classified``), weighs the converged fits of ``models`` by AIC pooled within each
    group (``model_aic``), and keeps the fires each group's fit used (``>= xmin``,
    groups with ``>= min_fire_count`` fires).

    Returns:
        SimpleNamespace with ``key``, ``classification``, ``grouping``, ``xmin``,
        ``min_fire_count``, ``groups``, ``samples`` (group -> (sorted sizes, fire
        times on the fits' trend scale)) and ``drawn`` (rows with AIC weight
        ``>= min_weight`` and a density, weight in column ``weight``).
    """
    key = dataset.upper()
    if key not in DATASETS:
        raise ValueError(f"dataset must be one of {list(DATASETS)}, got {dataset!r}")
    classification = classification.upper()
    if classification not in mp.GROUPINGS:
        raise ValueError(f"classification must be one of {list(mp.GROUPINGS)}, got {classification!r}")
    load_classified, file_prefix = DATASETS[key]
    if grouping is None:
        grouping = next(iter(mp.GROUPINGS[classification]))
    group_col = mp.GROUPINGS[classification][grouping]
    models = ALL_MODELS if models is None else tuple(models)

    if fits is None:
        # same naming as mtbs_pipeline.output_stem, with the run's min_fire made explicit
        stem = (f"{file_prefix(region)}_{classification.lower()}_{grouping}_"
                f"{dio.minfire_tag(min_fire)}_nmin{min_fire_count}")
        fits = pd.read_csv(cfg.load_paths().output / "fits" / f"{stem}.csv")
    xmin = float(fits["xmin"].iloc[0])
    weighted = model_aic(fits, models)  # converged rows, weights pooled over `models` within each group
    weighted["weight"] = weighted["aic_weight_pooled"]
    if weighted.empty:
        raise ValueError(f"no converged fits for models {models}")

    if classified is None:
        classified = load_classified(classification, region)
    df, kept, _ = mp.prepare_groups(classified, group_col, xmin, min_fire_count)

    if groups is None:
        groups = sorted(weighted["group"].unique())
    elif isinstance(groups, str):
        groups = [groups]
    missing = [g for g in groups if g not in kept or g not in set(weighted["group"])]
    if missing:
        raise ValueError(f"no fits or too few fires for group(s) {missing}")

    strong = weighted[weighted["group"].isin(groups) & (weighted["weight"] >= min_weight)]
    for row in strong[~strong["distribution"].isin(list(FAMILY_STYLE))].itertuples():
        warnings.warn(f"{row.group}: {row.distribution} ({row.model}) has AIC weight {row.weight:.2f} "
                      "but no density to draw; not drawn")
    drawn = strong[strong["distribution"].isin(list(FAMILY_STYLE))]

    nonstationary_drawn = drawn["model"].ne("stationary").any()
    if nonstationary_drawn:
        need = {"year_center", "trend_unit_years"} - set(fits.columns)
        if need:
            raise ValueError(f"fits table lacks {sorted(need)}, needed for the nonstationary fits")
        if "year" not in df.columns:
            raise ValueError("classified fire table has no 'year' column, needed for the nonstationary fits")
        year_center = float(fits["year_center"].iloc[0])
        unit = float(fits["trend_unit_years"].iloc[0])

    samples = {}
    for group in groups:
        sub = df[df[group_col] == group].sort_values("area_km2")
        data = sub["area_km2"].to_numpy(dtype=float)
        n_fit = int(fits.loc[fits["group"] == group, "n_fires"].iloc[0])
        if len(data) != n_fit:
            raise ValueError(f"{group}: {len(data)} fires >= {xmin:g} km² but the fit used {n_fit}; "
                             "the classified fire table and the fits file are out of sync")
        t = (sub["year"].to_numpy(dtype=float) - year_center) / unit if nonstationary_drawn else 0.0
        samples[group] = (data, t)
    return SimpleNamespace(key=key, classification=classification, grouping=grouping, xmin=xmin,
                           min_fire_count=min_fire_count, groups=groups, samples=samples, drawn=drawn)


def _text_row(label):
    """Legend row with a label and no line: a section header or a spacer."""
    return Line2D([], [], linestyle="none", label=label)


def _model_legend_handles(drawn, min_weight, family_style, markers):
    """Legend sections for the drawn fits: family (colour), model (line style), AIC weight (opacity)."""
    families = [f for f in family_style if f in set(drawn["distribution"])]
    models = [m for m in ALL_MODELS if m in set(drawn["model"])]
    handles = [_text_row("Distribution")]
    handles += [Line2D([], [], color=family_style[f]["color"], linewidth=2,
                       marker=family_style[f]["marker"] if markers else None, label=family_style[f]["label"])
                for f in families]
    handles += [_text_row(" "), _text_row("Model")]
    handles += [Line2D([], [], color="black", linewidth=2, linestyle=MODEL_LINESTYLE[m], label=MODEL_STYLE[m]["label"])
                for m in models]
    handles += [_text_row(" "), _text_row("AIC weight")]
    key = [min_weight] + [w for w in (0.25, 0.5, 1.0) if w > min_weight]
    handles += [Line2D([], [], color="black", linewidth=2, alpha=_weight_alpha(w), label=f"{w:g}") for w in key]
    return handles


def _model_grid(n_panels, ncols, n_legend_rows):
    """Grid of 4.5 in panels with room on the right for a legend of ``n_legend_rows`` rows."""
    ncols = min(ncols, n_panels)
    nrows = -(-n_panels // ncols)
    # at least as tall as the legend (about 0.24 in per row at 11 pt), so a one-row figure does not clip it
    height = max(4.5 * nrows, 0.24 * n_legend_rows + 1.0)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols + 3, height), squeeze=False, layout="constrained")
    return fig, axes.ravel()


def _finish_model_grid(fig, axes, panel_titles, handles, xlabel, ylabel):
    """Group title upper left and bold panel letter upper right, sectioned legend, shared axis labels."""
    for k, (ax, title) in enumerate(zip(axes, panel_titles)):
        ax.set_title(title, fontsize=PANEL_TITLE_SIZE, loc="left")
        ax.set_title(_panel_letter(k), fontsize=PANEL_TITLE_SIZE, loc="right", fontweight="bold")
    for ax in axes[len(panel_titles):]:
        ax.set_visible(False)
    legend = fig.legend(handles=handles, loc="outside right center", fontsize=11, frameon=False)
    for text in legend.get_texts():
        if text.get_text() in LEGEND_HEADERS:
            text.set_fontweight("bold")
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)


def _model_figure_name(prefix, s):
    name = f"{prefix}_{slugify(s.key)}-{s.classification}-{slugify(s.grouping)}"
    if len(s.groups) == 1:
        name += f"_{slugify(s.groups[0])}"
    return name + f"_nmin{s.min_fire_count}_{dio.minfire_tag(s.xmin)}"


# ---------------------------------------------------------------- Q–Q figure


def _qq_panel(ax, data, t, rows, xmin, markers):
    """Data quantiles (y) against each model's quantiles (x), weakest model first, plus the 1:1 line."""
    lo, hi = data[0], data[-1]
    for row in rows.sort_values("weight").itertuples():
        style = FAMILY_STYLE[row.distribution]
        q = mixture_quantiles(row.distribution, _coef_from_row(row),
                              0.0 if row.model == "stationary" else t, xmin, len(data))
        if not np.all(np.isfinite(q)):
            warnings.warn(f"skipping {row.distribution} ({row.model}): no valid density")
            continue
        ax.plot(q, data, color=style["color"], linestyle=MODEL_LINESTYLE[row.model], linewidth=2,
                alpha=_weight_alpha(row.weight), marker=style["marker"] if markers else None,
                markevery=0.1, markersize=5, zorder=2 + row.weight, label=f"_{row.distribution}:{row.model}")
        lo, hi = min(lo, q[0]), max(hi, q[-1])
    # two points make axline straight in display space, i.e. y = x on log-log axes
    ax.axline((xmin, xmin), (10 * xmin, 10 * xmin), color=REFERENCE_COLOR, linewidth=1, zorder=1,
              label="_reference")
    ax.set(xscale="log", yscale="log", xlim=(lo / 1.5, hi * 1.5), ylim=(lo / 1.5, hi * 1.5))
    ax.set_aspect("equal")


def plot_fit_qq(
    dataset="MTBS",
    classification="EVT",
    grouping=None,
    groups=None,
    min_fire=None,
    min_fire_count=100,
    region=None,
    min_weight=0.05,
    models=None,
    ncols=3,
    markers=False,
    fits=None,
    classified=None,
    save_figs=False,
):
    """Q–Q plot of each group's fire sizes against its well-supported fitted models.

    Reads the ``fit-mtbs-dataset`` results for ``dataset`` / ``classification`` /
    ``grouping`` (``output/fits/<stem>.csv``) and the cached classified fire table,
    keeps the fires the fit used (``>= xmin``, groups with ``>= min_fire_count``
    fires), and draws one panel per group: observed quantiles (y) against model
    quantiles (x). Each line is one (family, model) fit:

    * colour = distribution family, line style = model (stationary, or which
      parameters are nonstationary);
    * opacity = AIC weight, pooled in each group across all of ``models``
      (``model_aic``), so stationary and nonstationary fits share one scale. Fits
      with weight below ``min_weight`` are not drawn.

    For a nonstationary fit the model quantiles are those of its distribution
    averaged over the group's fire years (``mixture_quantiles``); for a stationary
    fit they are the fitted distribution's. The thin grey line is y = x. Panels are
    labelled a, b, c, ... (bold, upper right).

    Args:
        dataset (str): Fire dataset; only ``"MTBS"`` has classified fits so far.
        classification (str): ``"EVT"`` or ``"MODIS"`` (keys of ``mtbs_pipeline.GROUPINGS``).
        grouping (str, optional): Sub-level, e.g. ``"physiognomy"``. Defaults to the
            classification's first grouping.
        groups (str | list[str], optional): Groups to plot. Defaults to every fitted group.
        min_fire (float, optional): xmin of the fit run, used to find its file.
            Defaults to ``min_fire``.
        min_fire_count (int): Minimum fires per group of the run (part of the file name).
        region (str, optional): MTBS region of the run. Defaults to ``mtbs_region``.
        min_weight (float): Smallest AIC weight drawn.
        models (tuple, optional): Models to weigh and draw. Defaults to ``ALL_MODELS``
            (stationary, ns_both, ns_p1, ns_p2); ``("stationary",)`` gives the
            stationary-only plot.
        ncols (int): Panels per row.
        markers (bool): Add sparse family markers as a second cue besides colour
            (e.g. for greyscale print).
        fits (DataFrame, optional): Results table to use instead of reading the CSV.
        classified (DataFrame, optional): Classified fire table to use instead of loading it.
        save_figs (bool): If True, save the figure to ``FIGS_DIR``.

    Returns:
        matplotlib.figure.Figure
    """
    s = _fit_samples(dataset, classification, grouping, groups, min_fire, min_fire_count, region,
                     models, min_weight, fits, classified)
    handles = _model_legend_handles(s.drawn, min_weight, FAMILY_STYLE, markers)
    handles += [_text_row(" "), Line2D([], [], color=REFERENCE_COLOR, linewidth=1, label="1:1 line")]

    fig, axes = _model_grid(len(s.groups), ncols, len(handles))
    for ax, group in zip(axes, s.groups):
        data, t = s.samples[group]
        _qq_panel(ax, data, t, s.drawn[s.drawn["group"] == group], s.xmin, markers)
    _finish_model_grid(fig, axes, [f"{g} (n = {len(s.samples[g][0]):,})" for g in s.groups], handles,
                       "Model quantile (km²)", "Observed quantile (km²)")
    finish_fig(_model_figure_name("qq_fits", s), save_figs, fig=fig, tag=False)  # tag from the fit's xmin
    return fig


# ---------------------------------------------------------------- CCDF figure


def _ccdf_panel(ax, data, t, rows, xmin, markers):
    """Each model's CCDF (weakest model first) under the empirical CCDF (black steps)."""
    n = len(data)
    x_top = 2.0 * data[-1]  # models run a little past the largest fire, to show their tails
    for row in rows.sort_values("weight").itertuples():
        style = CCDF_FAMILY_STYLE[row.distribution]
        curve = mixture_survival(row.distribution, _coef_from_row(row),
                                 0.0 if row.model == "stationary" else t, xmin)
        if curve is None:
            warnings.warn(f"skipping {row.distribution} ({row.model}): no valid density")
            continue
        x, surv = curve
        keep = x <= x_top
        ax.plot(x[keep], surv[keep], color=style["color"], linestyle=MODEL_LINESTYLE[row.model], linewidth=2,
                alpha=_weight_alpha(row.weight), marker=style["marker"] if markers else None,
                markevery=0.1, markersize=5, zorder=2 + row.weight, label=f"_{row.distribution}:{row.model}")
    # P(X >= x) is (n - i + 1) / n on (x_(i-1), x_(i)] -- left-continuous, so it drops just after
    # each fire: where="pre" draws exactly that, ending on the 1/n plateau at the largest fire
    ax.step(data, (n - np.arange(n)) / n, where="pre", color=EMPIRICAL_COLOR, linewidth=1.2, zorder=4,
            label="_empirical")
    ax.set(xscale="log", yscale="log", xlim=(xmin / 1.15, x_top), ylim=(0.3 / n, 1.6))


def plot_fit_ccdf(
    dataset="MTBS",
    classification="EVT",
    grouping=None,
    groups=None,
    min_fire=None,
    min_fire_count=100,
    region=None,
    min_weight=0.05,
    models=None,
    ncols=3,
    markers=False,
    fits=None,
    classified=None,
    save_figs=False,
):
    """CCDF of each group's fire sizes with its well-supported fitted models overlaid.

    Same inputs and line encoding as ``plot_fit_qq``: one panel per group, the
    empirical CCDF ``P(X >= x)`` of the fires the fit used as a black step line, and
    each (family, model) fit's CCDF conditioned on ``X >= xmin``:

    * colour = distribution family (``CCDF_FAMILY_STYLE``: no family is black),
      line style = model (stationary, or which parameters are nonstationary);
    * opacity = AIC weight, pooled in each group across all of ``models``. Fits with
      weight below ``min_weight`` are not drawn.

    A nonstationary fit's CCDF is its distribution averaged over the group's fire
    years (``mixture_survival``). Model curves run to twice the largest fire. Panels
    are labelled a, b, c, ... (bold, upper right).

    Args:
        See ``plot_fit_qq``; all arguments have the same meaning.

    Returns:
        matplotlib.figure.Figure
    """
    s = _fit_samples(dataset, classification, grouping, groups, min_fire, min_fire_count, region,
                     models, min_weight, fits, classified)
    handles = [_text_row("Data"), Line2D([], [], color=EMPIRICAL_COLOR, linewidth=1.2, label="Empirical CCDF"),
               _text_row(" ")]
    handles += _model_legend_handles(s.drawn, min_weight, CCDF_FAMILY_STYLE, markers)

    fig, axes = _model_grid(len(s.groups), ncols, len(handles))
    for ax, group in zip(axes, s.groups):
        data, t = s.samples[group]
        _ccdf_panel(ax, data, t, s.drawn[s.drawn["group"] == group], s.xmin, markers)
    _finish_model_grid(fig, axes, [f"{g} (n = {len(s.samples[g][0]):,})" for g in s.groups], handles,
                       r"Fire size, $x$ (km²)", r"Exceedance probability, $P(X \geq x)$")
    finish_fig(_model_figure_name("ccdf_fits", s), save_figs, fig=fig, tag=False)  # tag from the fit's xmin
    return fig


# ---------------------------------------------------------------- distribution comparison

NS_MODELS = ("ns_both", "ns_p1", "ns_p2")
ALL_MODELS = ("stationary",) + NS_MODELS
# model argument of plot_dist_comparison -> the fits-table models it shows
MODEL_SETS = {"stationary": ("stationary",), "nonstationary": NS_MODELS, "all": ALL_MODELS}
AIC_FEATURES = ("delta_aic", "aic_weight")
AIC_SCOPES = ("conditional", "pooled")

# Stationary bars are black. The nonstationary models are told apart by position in
# each cluster, a grey step and a white hatch. The best bar keeps its fill and gets
# a red outline, drawn as a separate unfilled bar so the hatch stays white.
MODEL_STYLE = {
    "stationary": {"color": "black", "hatch": "", "label": "Stationary"},
    "ns_both": {"color": "black", "hatch": "", "label": "All parameters nonstationary"},
    "ns_p1": {"color": "0.35", "hatch": "//", "label": "First parameter nonstationary"},
    "ns_p2": {"color": "0.6", "hatch": "..", "label": "Second parameter nonstationary"},
}
# In the all-models chart, stationary bars are hollow: black is taken by ns_both,
# whose style stays the same as in the nonstationary chart.
ALL_MODEL_STYLE = {
    **MODEL_STYLE,
    "stationary": {"color": "white", "edgecolor": "black", "hatch": "", "label": "Stationary"},
}
HIGHLIGHT_COLOR = "red"
HIGHLIGHT_WIDTH = 2.5
NC_LABEL = "NC"

FAMILY_LABELS = {
    **{f: s["label"] for f, s in FAMILY_STYLE.items()},
    "weibull_excess": "Weibull (excess)",
    "lognormal_excess": "Lognormal (excess)",
    "stretched_exponential": "Stretched exponential",
}
PARAM_SYMBOLS = {"alpha": r"\alpha", "beta": r"\beta", "lambda": r"\lambda", "mu": r"\mu",
                 "sigma": r"\sigma", "xi": r"\xi", "k": "k"}
FEATURE_LABELS = {
    "aic_weight": "AIC weight",
    "delta_aic": r"$\Delta$AIC",
    "delta_aic_group": r"$\Delta$AIC (all models)",
    "aic": "AIC",
    "bic": "BIC",
    "loglik": "Log-likelihood",
    "delta_loglik": r"$\Delta$ log-likelihood",
    "delta_loglik_static": r"$\Delta$ log-likelihood (stationary)",
    "lr_stat": "Likelihood-ratio statistic",
    "lr_pvalue": "Likelihood-ratio p-value",
}
# Features where the smallest value marks the best fit (the rest: the largest).
LOWER_IS_BETTER = {"delta_aic", "delta_aic_group", "aic", "bic", "delta_loglik", "delta_loglik_static"}
# x-axis order of both chart types, so stationary and nonstationary figures line up:
# the families with nonstationary fits first, then the stationary-only variants.
FAMILY_ORDER = (
    "weibull", "generalized_pareto", "lognormal", "truncated_power_law", "power_law", "exponential",
    "weibull_excess", "lognormal_excess",
)


def _family_order(dists):
    """``dists`` in ``FAMILY_ORDER``; families not listed follow in their given order."""
    dists = list(dists)
    return [d for d in FAMILY_ORDER if d in dists] + [d for d in dists if d not in FAMILY_ORDER]


def _akaike(aic, by):
    """ΔAIC and Akaike weights of ``aic`` among the rows sharing the keys ``by``."""
    delta = aic - aic.groupby(by).transform("min")
    w = np.exp(-0.5 * delta)
    return delta, w / w.groupby(by).transform("sum")


def _converged(fits):
    return fits[fits["converged"].eq(True)] if "converged" in fits.columns else fits


def model_aic(fits, models=ALL_MODELS):
    """Converged rows of ``models`` with ΔAIC and Akaike weights computed two ways.

    * ``conditional`` (``delta_aic_conditional``, ``aic_weight_conditional``): within
      each (group, model). It ranks the families given the model, e.g. which
      parameters are assumed nonstationary (``ns_both``, ``ns_p1`` or ``ns_p2``).
    * ``pooled`` (``delta_aic_pooled``, ``aic_weight_pooled``): within each group,
      across all of ``models``. The best (family, model) pair overall, so the data
      choose the model. With the default ``ALL_MODELS`` that includes stationary
      fits, so it also decides whether any parameter is nonstationary.

    Rows with ``converged == False`` are dropped, and the weights are normalised over
    the rows that remain. The CSV's ``delta_aic`` / ``aic_weight`` are the
    conditional ones and its ``delta_aic_group`` the pooled ΔAIC over all models,
    both before any filtering.
    """
    out = _converged(fits[fits["model"].isin(models)]).copy()
    aic = out["aic"].astype(float)
    out["delta_aic_conditional"], out["aic_weight_conditional"] = _akaike(aic, [out["group"], out["model"]])
    out["delta_aic_pooled"], out["aic_weight_pooled"] = _akaike(aic, [out["group"]])
    return out


def nonstationary_aic(fits):
    """``model_aic`` over the three nonstationary models only (pooled = across ns_both / ns_p1 / ns_p2).

    One-parameter families only have ``ns_both`` and compete with that row alone.
    """
    return model_aic(fits, NS_MODELS)


def _best_mask(y, per_column, lower):
    """Mask of the best finite entry of ``y`` (smallest if ``lower``), per column if ``per_column``."""
    best = np.zeros(y.shape, bool)
    blocks = [[j] for j in range(y.shape[1])] if per_column else [list(range(y.shape[1]))]
    for cols in blocks:
        sub = np.where(np.isfinite(y[:, cols]), y[:, cols], np.nan)
        if np.isnan(sub).all():
            continue
        i, j = np.unravel_index(np.nanargmin(sub) if lower else np.nanargmax(sub), sub.shape)
        best[i, cols[j]] = True
    return best


def _panel_letter(k):
    """Panel label for the ``k``-th panel: a ... z, then aa, ab, ..."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return letters[k] if k < 26 else letters[k // 26 - 1] + letters[k % 26]


def _feature_label(feature):
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def _in_sentence(label):
    """``label`` for use mid-sentence: lower-case first letter unless it starts an acronym or math."""
    return label if label.startswith("$") or label[:2].isupper() else label[0].lower() + label[1:]


def _dist_label(dist, p1_name=None, p2_name=None, params=False):
    label = FAMILY_LABELS.get(dist, dist.replace("_", " ").capitalize())
    if params:
        symbols = [f"${PARAM_SYMBOLS.get(n, n)}$" for n in (p1_name, p2_name) if isinstance(n, str)]
        if symbols:
            label += f" ({', '.join(symbols)})"
    return label


def _resolve_highlight(highlight, feature):
    if highlight == "auto":
        return "min" if feature in LOWER_IS_BETTER else "max"
    if highlight not in ("min", "max", None):
        raise ValueError(f"highlight must be 'auto', 'min', 'max' or None, got {highlight!r}")
    return highlight


def _highlight_handle(highlight, feature_label, facecolor, scope=""):
    text = f"{'Lowest' if highlight == 'min' else 'Highest'} {_in_sentence(feature_label)}{scope}"
    return Patch(facecolor=facecolor, edgecolor=HIGHLIGHT_COLOR, linewidth=HIGHLIGHT_WIDTH, label=text)


def _nc_handle():
    return Patch(facecolor="none", edgecolor="none", label=f"{NC_LABEL}: did not converge")


def _cluster_positions(slots):
    """x of each (family, series) bar, centred on the family's tick, and the bar width.

    ``slots[i, j]`` is True where family ``i`` has a bar for series ``j``; a family
    with fewer series (e.g. one-parameter families) gets a narrower, centred cluster.
    """
    bar_w = 0.8 / slots.shape[1]
    rank = np.cumsum(slots, axis=1) - 1
    offsets = (rank - (slots.sum(axis=1, keepdims=True) - 1) / 2) * bar_w
    return np.arange(slots.shape[0])[:, None] + offsets, bar_w


def _bar_panel(ax, xpos, bar_w, y, slots, styles, value_fmt, rotate, connect, highlight, per_column):
    """One panel: a bar series per column of ``y`` (style ``styles[j]``) at the ``slots`` entries.

    A slot whose value is not finite gets an empty bar labelled ``NC_LABEL``. The best
    finite value (``highlight`` ``"min"`` / ``"max"``; per series if ``per_column``)
    gets a red outline. Returns True if any slot was NC.
    """
    finite = np.isfinite(y) & slots
    for j, style in enumerate(styles):
        rows = slots[:, j]
        if not rows.any():
            continue
        ok = finite[rows, j]
        # white edges leave a gap between neighbouring fills; hollow styles set their own edge
        bars = ax.bar(xpos[rows, j], np.where(ok, y[rows, j], 0.0), width=bar_w, color=style["color"],
                      hatch=style.get("hatch", ""), edgecolor=style.get("edgecolor", "white"),
                      linewidth=0.8 * ok, label=f"_{style['key']}")
        ax.bar_label(bars, labels=[value_fmt.format(v) if good else NC_LABEL for v, good in zip(y[rows, j], ok)],
                     padding=2, fontsize=8, rotation=90 if rotate else 0)
        if connect:
            ax.plot(xpos[:, j], np.where(slots[:, j], y[:, j], np.nan), color=style.get("edgecolor", style["color"]),
                    linestyle="-", marker="o", linewidth=1.2, markersize=4, zorder=3)  # presets cycle styles
    if highlight is not None:
        bi, bj = np.nonzero(_best_mask(np.where(finite, y, np.nan), per_column, highlight == "min"))
        ax.bar(xpos[bi, bj], y[bi, bj], width=bar_w, fill=False, edgecolor=HIGHLIGHT_COLOR,
               linewidth=HIGHLIGHT_WIDTH, zorder=4, label="_highlight")
    return bool((slots & ~finite).any())


def _bar_grid(n_panels, ncols, panel_size):
    """Figure with ``n_panels`` panels on an ``ncols``-wide grid, all sharing one y-axis.

    Returns ``(fig, flat array of axes, ncols)`` (``ncols`` capped at ``n_panels``).
    """
    ncols = min(ncols, n_panels)
    nrows = -(-n_panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False, sharey=True, layout="constrained")
    return fig, axes.ravel(), ncols


def _finish_bar_grid(fig, axes, ncols, panel_titles, tick_labels, ylim, pad_top, ylabel, handles, title):
    """Shared layout of the bar-chart grids.

    Family names on the bottom panel of each column, y tick labels on the left column
    (the axis is shared), group title upper left and bold panel letter upper right,
    one figure-level y label, the legend below the panels, optional figure title.
    """
    n = len(panel_titles)
    x = np.arange(len(tick_labels))
    for k, (ax, panel_title) in enumerate(zip(axes, panel_titles)):
        ax.set_xticks(x, tick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=11)
        if k + ncols < n:  # another panel below shows the family names
            ax.tick_params(labelbottom=False)
        if k % ncols:  # the left column shows the (shared) y tick labels
            ax.tick_params(labelleft=False)
        # 14 pt as in plot_fit_qq: at the presets' 20 pt, long titles run into the letter
        ax.set_title(panel_title, loc="left", fontsize=PANEL_TITLE_SIZE)
        ax.set_title(_panel_letter(k), loc="right", fontweight="bold", fontsize=PANEL_TITLE_SIZE)
    for ax in axes[n:]:
        ax.set_visible(False)

    # set once, after every panel is drawn: the axis is shared, so the autoscaled range covers them all
    ymin, ymax = axes[0].get_ylim() if ylim is None else ylim
    axes[0].set_ylim(ymin - 0.08 * (ymax - ymin), ymax + pad_top * (ymax - ymin))
    if ylim is not None:  # no ticks in the label padding (e.g. 1.25 on an AIC-weight axis)
        axes[0].set_yticks([t for t in axes[0].get_yticks() if ylim[0] - 1e-9 <= t <= ylim[1] + 1e-9])
    fig.supylabel(ylabel)  # one shared label: per-row copies overlap when the label is long

    if handles:
        # one row fits about two entries per panel column; wrap to two rows beyond that
        per_row = len(handles) if len(handles) <= 2 * ncols else -(-len(handles) // 2)
        fig.legend(handles=handles, loc="outside lower center", ncols=per_row, fontsize=11, frameon=False)
    if title:
        fig.suptitle(title)


def _select_groups(groups, available, what):
    if groups is None:
        return list(available)
    groups = [groups] if isinstance(groups, str) else list(groups)
    missing = [g for g in groups if g not in set(available)]
    if missing:
        raise ValueError(f"no {what} for group(s) {missing}")
    return groups


def plot_dist_comparison(
    fits,
    feature,
    model="stationary",
    aic_scope="conditional",
    groups=None,
    ylim=None,
    highlight="auto",
    connect=None,
    ncols=3,
    panel_size=(5.5, 4.0),
    value_fmt="{:.2f}",
    title=None,
    save_figs=False,
):
    """Bar chart of one fit statistic per distribution, one panel per group (grid of ``ncols``).

    ``model="stationary"``: one black bar per family. The ``feature`` column is
    plotted unchanged.

    ``model="nonstationary"``: one bar per nonstationary model of each family:
    ``ns_both``, ``ns_p1`` and ``ns_p2``, centred on the family's tick (one-parameter
    families have ``ns_both`` only, drawn at the centre).

    ``model="all"``: the stationary fit (hollow bar) and the three nonstationary
    models of each family side by side.

    For those two, ``feature`` in ``AIC_FEATURES`` (``"delta_aic"``, ``"aic_weight"``)
    comes from ``model_aic`` over the shown models, in the requested ``aic_scope``:

    * ``"conditional"``: within each model, i.e. the best family given the model
      (e.g. which parameters are nonstationary). Each model has its own best bar.
    * ``"pooled"``: across all shown models, i.e. the best (family, model) pair
      overall. One best bar per group. With ``model="all"`` this includes the
      stationary fits, so it also tells whether a nonstationary model is preferred.

    Any other column (``loglik``, ``lr_pvalue``, ...) is plotted unchanged, and
    ``aic_scope`` then only sets which bars are highlighted.

    Panels are labelled a, b, c, ... (bold, upper right). The best bar gets a red
    outline. A family/model fitted in some group but not converged (or missing, or
    non-finite) in a panel is labelled "NC".

    Args:
        fits (DataFrame): ``fit-mtbs-dataset`` results table (all models or a subset).
            Non-converged rows may be included or already removed; both give "NC".
        feature (str): Column to plot, or ``"delta_aic"`` / ``"aic_weight"``.
        model (str): ``"stationary"``, ``"nonstationary"`` or ``"all"``.
        aic_scope (str): ``"conditional"`` or ``"pooled"`` (not used for stationary).
        groups (str | list[str], optional): Groups to plot. Defaults to all, in table order.
        ylim (tuple, optional): y-range before padding. All panels share one y-axis
            (tick labels on the left column only); defaults to the range of all panels.
        highlight (str | None): ``"max"``, ``"min"``, ``None`` (no outline) or
            ``"auto"``: ``"min"`` for ``LOWER_IS_BETTER`` features (e.g. ΔAIC),
            ``"max"`` otherwise (e.g. AIC weight).
        connect (bool, optional): Join the bar tops with a line. Defaults to True for
            stationary, False otherwise.
        ncols (int): Panels per row.
        panel_size (tuple): (width, height) of each panel in inches.
        value_fmt (str): Format of the value printed above each bar.
        title (str, optional): Figure title. Defaults to none (left to the caption).
        save_figs (bool): If True, save the figure to ``FIGS_DIR``.

    Returns:
        (Figure, np.ndarray of the group Axes, in ``groups`` order)
    """
    if model not in MODEL_SETS:
        raise ValueError(f"model must be one of {list(MODEL_SETS)}, got {model!r}")
    if aic_scope not in AIC_SCOPES:
        raise ValueError(f"aic_scope must be one of {AIC_SCOPES}, got {aic_scope!r}")
    multi = model != "stationary"  # several model series per family
    if multi:
        attempted = fits[fits["model"].isin(MODEL_SETS[model])]
        table = model_aic(fits, MODEL_SETS[model])
        models = tuple(m for m in MODEL_SETS[model] if m in set(attempted["model"]))
        column = f"{feature}_{aic_scope}" if feature in AIC_FEATURES else feature
    else:
        attempted = fits[fits["model"] == "stationary"]
        table = _converged(attempted)
        models = ("stationary",)
        column = feature
    if attempted.empty:
        raise ValueError(f"no {model} rows in the fits table")
    if column not in table.columns:
        raise KeyError(f"column {column!r} not in the fits table")
    highlight = _resolve_highlight(highlight, feature)
    if connect is None:
        connect = not multi
    groups = _select_groups(groups, attempted["group"].unique(), f"{model} fits")

    # A slot is a (family, model) fitted in at least one group; within a panel it is
    # "NC" when that group's fit did not converge, is missing, or is not finite.
    dists = _family_order(attempted["distribution"].unique())
    slots = (attempted.groupby(["distribution", "model"]).size().unstack("model")
             .reindex(index=dists, columns=list(models)).notna().to_numpy())
    xpos, bar_w = _cluster_positions(slots)
    style_set = ALL_MODEL_STYLE if model == "all" else MODEL_STYLE
    styles = [{"key": m, **style_set[m]} for m in models]

    param_names = attempted.groupby("distribution")[["p1_name", "p2_name"]].first()
    tick_labels = [_dist_label(d, *param_names.loc[d], params=multi) for d in dists]
    n_fires = attempted.groupby("group")["n_fires"].first()
    values = table.groupby(["group", "distribution", "model"])[column].first()
    per_column = multi and aic_scope == "conditional"

    fig, axes, ncols = _bar_grid(len(groups), ncols, panel_size)
    any_nc = False
    for ax, group in zip(axes, groups):
        y = (values.loc[group].unstack("model").reindex(index=dists, columns=list(models))
             .to_numpy(dtype=float)) if group in values.index.get_level_values(0) else np.full(slots.shape, np.nan)
        any_nc |= _bar_panel(ax, xpos, bar_w, y, slots, styles, value_fmt, rotate=multi, connect=connect,
                             highlight=highlight, per_column=per_column)

    label = _feature_label(feature)
    ylabel = label
    if multi and feature in AIC_FEATURES:
        across = "all models" if model == "all" else "nonstationary models"
        ylabel += " (within model)" if per_column else f" (across {across})"
    handles = []
    if multi:
        handles += [Patch(facecolor=s["color"], hatch=s["hatch"], edgecolor=s.get("edgecolor", "white"),
                          label=s["label"]) for s in styles]
    if highlight is not None:
        handles.append(_highlight_handle(highlight, label, "white" if multi else "black",
                                         " within each model" if per_column else ""))
    if any_nc:
        handles.append(_nc_handle())
    _finish_bar_grid(fig, axes, ncols, [f"{g} (n = {n_fires[g]:,})" for g in groups], tick_labels, ylim,
                     pad_top=0.3 if multi else 0.12,  # room for the value labels (rotated when several models)
                     ylabel=ylabel, handles=handles, title=title)

    name = "dist_comparison"
    if {"classification", "grouping"} <= set(attempted.columns):
        name += f"_{attempted['classification'].iloc[0]}-{slugify(attempted['grouping'].iloc[0])}"
    name += f"_{model}" + (f"-{aic_scope}" if multi else "") + f"_{slugify(feature)}"
    if len(groups) == 1:
        name += f"_{slugify(groups[0])}"
    if "xmin" in attempted.columns:
        finish_fig(name + f"_{dio.minfire_tag(attempted['xmin'].iloc[0])}", save_figs, fig=fig, tag=False)
    else:
        finish_fig(name, save_figs, fig=fig)
    return fig, axes[:len(groups)]


# Fill colour per run in ``plot_dataset_comparison`` (Okabe–Ito; no red, which marks the best bar).
DATASET_COLORS = ("#000000", "#E69F00", "#009E73", "#CC79A7", "#56B4E9")


def plot_dataset_comparison(
    datas,
    feature,
    labels=None,
    colors=None,
    series_noun="dataset",
    groups=None,
    ylim=None,
    highlight="auto",
    connect=True,
    ncols=3,
    panel_size=(5.5, 4.0),
    value_fmt="{:.2f}",
    title=None,
):
    """Stationary fit statistic per distribution for several fit runs side by side, one panel per group.

    Each run (e.g. a different minimum fire size) is one bar series in its own colour.
    The layout matches ``plot_dist_comparison``: a grid of ``ncols``, one shared
    y-axis, bold panel letters, families in ``FAMILY_ORDER``. Each run's best bar
    gets a red outline, and a family that did not converge in a run is labelled "NC".
    A group missing from a run (e.g. too few fires) has no bars for it and "–" as
    its n. The figure is not saved; pass it to ``finish_fig``.

    Args:
        datas (list[DataFrame]): Fits tables, one per run. Only converged stationary rows are used.
        feature (str): Column to plot, e.g. ``"aic_weight"`` or ``"delta_loglik"``.
        labels (list[str], optional): Legend label per run. Defaults to "Dataset 1", ...
        colors (list, optional): Fill colour per run. Defaults to ``DATASET_COLORS``.
        series_noun (str): What one run is, for the legend ("Highest AIC weight within
            each <series_noun>"), e.g. ``"minimum fire size"``.
        groups (str | list[str], optional): Groups to plot. Defaults to every group in
            any run, in first-seen order.
        ylim (tuple, optional): y-range before padding, shared by all panels.
        highlight (str | None): As in ``plot_dist_comparison``.
        connect (bool): Join each run's bar tops with a line.
        ncols (int): Panels per row.
        panel_size (tuple): (width, height) of each panel in inches.
        value_fmt (str): Format of the value printed above each bar.
        title (str, optional): Figure title. Defaults to none.

    Returns:
        (Figure, np.ndarray of the group Axes, in ``groups`` order)
    """
    n_data = len(datas)
    labels = [f"Dataset {i + 1}" for i in range(n_data)] if labels is None else list(labels)
    colors = list(DATASET_COLORS if colors is None else colors)
    if len(labels) != n_data:
        raise ValueError("need one label per dataset")
    if len(colors) < n_data:
        raise ValueError(f"need at least {n_data} colors")
    attempted = [d[d["model"] == "stationary"] if "model" in d.columns else d for d in datas]
    tables = [_converged(d) for d in attempted]
    for t in tables:
        if feature not in t.columns:
            raise KeyError(f"column {feature!r} not in the fits table")
    highlight = _resolve_highlight(highlight, feature)
    all_groups = pd.unique(pd.concat([d["group"] for d in attempted]))
    groups = _select_groups(groups, all_groups, "fits")

    dists = _family_order(pd.unique(pd.concat([d["distribution"] for d in attempted])))
    slots = np.column_stack([np.isin(dists, d["distribution"].unique()) for d in attempted])
    xpos, bar_w = _cluster_positions(slots)
    styles = [{"key": f"data{j}", "color": c} for j, c in enumerate(colors[:n_data])]
    values = [t.groupby(["group", "distribution"])[feature].first().unstack()
              .reindex(index=all_groups, columns=dists) for t in tables]
    present = np.array([[g in set(d["group"]) for d in attempted] for g in all_groups])
    n_fires = [d.groupby("group")["n_fires"].first() for d in attempted]

    fig, axes, ncols = _bar_grid(len(groups), ncols, panel_size)
    any_nc = False
    panel_titles = []
    for ax, group in zip(axes, groups):
        gi = list(all_groups).index(group)
        y = np.column_stack([v.loc[group].to_numpy(dtype=float) for v in values])
        any_nc |= _bar_panel(ax, xpos, bar_w, y, slots & present[gi], styles, value_fmt, rotate=n_data > 1,
                             connect=connect, highlight=highlight, per_column=True)
        ns = [f"{int(nf[group]):,}" if group in nf.index else "–" for nf in n_fires]
        panel_titles.append(f"{group} (n = {', '.join(ns)})")

    label = _feature_label(feature)
    handles = [Patch(facecolor=c, edgecolor="white", label=lab) for c, lab in zip(colors, labels)]
    if highlight is not None:
        handles.append(_highlight_handle(highlight, label, "white",
                                         f" within each {series_noun}" if n_data > 1 else ""))
    if any_nc:
        handles.append(_nc_handle())
    _finish_bar_grid(fig, axes, ncols, panel_titles, [_dist_label(d) for d in dists], ylim,
                     pad_top=0.3 if n_data > 1 else 0.12, ylabel=label, handles=handles, title=title)
    return fig, axes[:len(groups)]
