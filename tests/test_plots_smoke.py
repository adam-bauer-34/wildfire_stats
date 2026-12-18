"""Every plotting entry point runs on synthetic data (Agg backend)."""

import numpy as np
import pandas as pd
import pytest

from conftest import CORE_BIOMES, fake_overall_results, fake_timevary_results

from wildfire_stats.data import classification as dcls
from wildfire_stats.fitting import fits
from wildfire_stats.plotting import dataset_comp as pdc
from wildfire_stats.plotting import distributions as pdist
from wildfire_stats.plotting import fit_analysis as pfa
from wildfire_stats.plotting import landcover as plc
from wildfire_stats.plotting import temporal as ptemp
from wildfire_stats.reporting import summaries as rsum
from wildfire_stats.reporting import tables as rtab


@pytest.fixture
def tv_tables():
    tv = fake_timevary_results(CORE_BIOMES)
    df_both, df_p1, df_p2 = rsum.summarize_timevary_modes(tv)
    return df_both, df_p1, df_p2


def test_dataset_comp(fires):
    a, b = fires[:800], fires[800:1500]
    pdc.plot_cdf_vs_area(a, b, labels=("A", "B"))
    alpha, k = pdc.plot_alpha_vs_kuiper_with_min_cdf(a, b, np.linspace(0, 20, 30))
    assert 0 <= alpha <= 20 and k >= 0


def test_static_fit_plots_and_table(fires):
    df = fires[fires.modis_class_static.isin(CORE_BIOMES[:2])].rename(columns={"modis_class_static": "modis_class"})
    res = fits.fit_static_by_group(df, "modis_class", R=2)
    counts = df["modis_class"].value_counts()
    results_dicts = {"MTBS": res, "GFA": res, "Idaho": res}
    counts_dicts = {"MTBS": counts, "GFA": counts, "Idaho": counts}
    pdist.plot_distribution_params(results_dicts, counts_dicts, min_count=100)
    table = rtab.build_comparison_table(results_dicts, counts_dicts, min_n=100)
    assert not table.empty
    assert pdist.plot_modis_category_ccdf(df, CORE_BIOMES[0], which=["power_law", "lognormal"]) is not None


def test_group_ccdf_cdf_qq(fires, tv_tables, tmp_path, isolated_config):
    df_both, df_p1, df_p2 = tv_tables
    overall = fake_overall_results(CORE_BIOMES)
    summary = rsum.summarize_fits(df_both, df_p1, df_p2, overall)
    # includes fires below xmin, so sizes/years must be filtered together (regression test)
    fig = pdist.plot_group_ccdf_cdf_qq(fires, "Grasslands", col_name="modis_class_static", which=("lognormal",),
                                       timevary_summary=summary, timevary_dist="lognormal", save_figs=True)
    assert len(fig.axes) == 4
    fig = pdist.plot_group_ccdf_cdf_qq(fires, "Grasslands", col_name="modis_class_static",
                                       which=("lognormal", "power_law"), nonstationary=False,
                                       save_figs=True)
    assert len(fig.axes) == 3
    assert len(list((tmp_path / "figs").glob("*.png"))) == 2


def test_save_figs_dpi(fires, tmp_path, isolated_config):
    from PIL import Image

    figs = tmp_path / "figs"
    plc.plot_category_counts(fires, "modis_class_static")
    assert not figs.exists() or not list(figs.glob("*.png"))  # default: no save
    plc.plot_category_counts(fires, "modis_class_static", save_figs=True)
    (png,) = figs.glob("*category_counts_modis-class-static_minfire6p45.png")
    dpi = Image.open(png).info["dpi"]
    assert round(dpi[0]) == 300


def test_powerlaw_save_figs(fires, tmp_path, isolated_config):
    from PIL import Image
    from wildfire_stats.fitting import powerlaw as wfpl

    data = fires.area_km2.to_numpy()
    figs = tmp_path / "figs"
    wfpl.plot_ccdf_with_selected_fits(data, xmin=4, which=["lognormal"])
    assert not figs.exists() or not list(figs.glob("*.png"))  # default: no save
    wfpl.plot_ccdf_with_selected_fits(data, xmin=4, which=["lognormal"], save_figs=True)
    fit = wfpl.Fit(data, xmin=4)
    fit.plot_pdf(save_figs=True)
    fit.lognormal.plot_ccdf(save_figs=True)
    names = sorted(p.name.split("-", 3)[-1] for p in figs.glob("*.png"))
    assert names == [
        "ccdf_selected_fits_lognormal_minfire6p45.png",
        "data_pdf_minfire6p45.png",
        "lognormal_ccdf_minfire6p45.png",
    ]
    for png in figs.glob("*.png"):
        assert round(Image.open(png).info["dpi"][0]) == 300


def test_save_figs_minfire_override(fires, tmp_path, isolated_config):
    from wildfire_stats import config as cfg

    cfg.set_overrides(min_fire=4)
    plc.plot_category_counts(fires, "modis_class_static", save_figs=True)
    (png,) = (tmp_path / "figs").glob("*.png")
    assert png.name.endswith("category_counts_modis-class-static_minfire4.png")


def test_tail_scan(fires):
    fig, info = pdist.plot_tail_scan_ccdf_cdf_qq(
        fires, "Grasslands", col_name="modis_class_static", which=("lognormal",),
        candidate_percentiles=[50, 80], min_tail_n=20, R_boot_tail=2,
    )
    assert info["biome"] == "Grasslands" and fig is not None


def test_temporal_plots(fires, tv_tables):
    df_both, df_p1, df_p2 = tv_tables
    ptemp.plot_fire_counts_faceted(fires)
    ptemp.fire_threshold_analysis(fires, thresholds=[4, 8])
    ptemp.plot_distribution_evolution_ccdf_pdf(df_both, fires, df_p1=df_p1, df_p2=df_p2)
    counts_long, counts_wide = rsum.fires_time_series_by_ecoregion(fires, period_years=4, plot=True)
    assert set(counts_wide.columns) == set(CORE_BIOMES)
    out = fits.fit_poisson_tail_trend(dcls.build_refined_groups(fires, verbose=False),
                                      group_col="biome_refined", label_col="biome_refined")
    assert out["biome_refined"].nunique() == 9


def test_landcover_plots(fires):
    plc.plot_biome_facets(fires)
    df = fires.assign(EVT_NAME=np.where(fires.LONGITUDE < -110, "W", "E"))
    plc.plot_category_facets(df, col_name="EVT_NAME", min_fires=100)
    plc.plot_category_counts(df.assign(EVT_class=df.EVT_NAME), "EVT_class")

    rng = np.random.default_rng(0)
    v = pd.DataFrame({
        "gfa_class": rng.choice(CORE_BIOMES, 500),
        "modis_class": rng.choice(CORE_BIOMES, 500),
        "year": rng.integers(2003, 2017, 500),
    })
    confusion = pd.crosstab(v["gfa_class"], v["modis_class"])
    plc.plot_confusion_matrix(confusion)
    plc.plot_confusion_matrix(confusion, normalize=True)
    rtab.print_overall_metrics(confusion)
    metrics = plc.plot_confusion_by_period(v, {"a": (2003, 2008), "b": (2009, 2016)})
    rtab.print_period_metrics(metrics)
    assert set(metrics) == {"a", "b"}


def test_classification_agreement():
    df = pd.DataFrame({"year": [2003, 2004, 2010, 2020], "a": ["x", "y", "Unknown", "x"], "b": ["x", "z", "x", "y"]})
    rate, comp = rsum.classification_agreement(df, "a", "b")
    assert rate == 0.5 and len(comp) == 2


def _model_fits(fires):
    """Classified fires (two groups) and a fits table for the Q–Q / CCDF figures, with the pooled AIC weights."""
    xmin = 6.45
    classified = fires.assign(EVT_PHYS=np.where(fires.LONGITUDE < -110, "West", "East"))
    counts = classified[classified.area_km2 >= xmin].EVT_PHYS.value_counts()
    fams = {  # (model, distribution) -> p1, p2, p1 trend, ΔAIC
        ("stationary", "power_law"): (2.0, np.nan, np.nan, 0.0),
        ("stationary", "truncated_power_law"): (1.7, 0.002, np.nan, 1.0),
        ("stationary", "lognormal"): (0.5, 2.0, np.nan, 3.0),
        ("stationary", "weibull"): (0.5, 15.0, np.nan, 8.0),  # weight < 0.05: not drawn
        ("stationary", "exponential"): (0.05, np.nan, np.nan, 100.0),
        ("stationary", "lognormal_excess"): (1.0, 1.0, np.nan, 2.0),  # weight >= 0.05 but no density: warned
        ("ns_both", "power_law"): (2.0, np.nan, 0.05, 0.5),  # alpha rises 0.05 per decade
    }
    rows = [{"group": g, "model": m, "distribution": d, "p1": p1, "p2": p2, "p1_trend": tr,
             "aic": 1000.0 + da, "xmin": xmin, "n_fires": int(counts[g]),
             "year_center": 2004.0, "trend_unit_years": 10.0}
            for g in ("East", "West") for (m, d), (p1, p2, tr, da) in fams.items()]
    rel = np.exp(-0.5 * np.array([v[3] for v in fams.values()]))
    return classified, pd.DataFrame(rows), dict(zip(fams, rel / rel.sum()))


DRAWN_LINES = {"_power_law:stationary", "_truncated_power_law:stationary", "_lognormal:stationary",
               "_power_law:ns_both"}


def test_fit_qq(fires, tmp_path):
    from types import SimpleNamespace

    xmin = 6.45
    classified, fits_table, weight = _model_fits(fires)

    with pytest.warns(UserWarning, match="lognormal_excess .* no density"):
        fig = pfa.plot_fit_qq(fits=fits_table, classified=classified, save_figs=True)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == 2
    assert [ax.get_title(loc="right") for ax in axes] == ["a", "b"]  # panel labels
    for ax in axes:
        lines = {ln.get_label(): ln for ln in ax.get_lines()}
        assert set(lines) == DRAWN_LINES | {"_reference"}
        for key in (("stationary", "power_law"), ("stationary", "lognormal"), ("ns_both", "power_law")):
            alpha = pfa.WEIGHT_ALPHA_FLOOR + (1 - pfa.WEIGHT_ALPHA_FLOOR) * weight[key]
            assert lines[f"_{key[1]}:{key[0]}"].get_alpha() == pytest.approx(alpha)
        # the trend moves the nonstationary power law off the stationary one
        assert not np.allclose(lines["_power_law:ns_both"].get_xdata(), lines["_power_law:stationary"].get_xdata())
    legend = [t for t in fig.legends[0].get_texts()]
    assert [t.get_text() for t in legend if t.get_fontweight() == "bold"] == ["Distribution", "Model", "AIC weight"]
    assert {"Power law", "Stationary", "All parameters nonstationary", "0.05", "1:1 line"} <= {
        t.get_text() for t in legend}
    assert list((tmp_path / "figs").glob("*qq_fits_MTBS-EVT-physiognomy_nmin100_minfire6p45.png"))

    # coefficients from a table row: p = g(a), p_trend = g'(a) b; no trend -> b = 0
    row = SimpleNamespace(distribution="weibull", p1=0.5, p1_trend=0.05, p2=15.0, p2_trend=np.nan)
    np.testing.assert_allclose(pfa._coef_from_row(row), [np.log(0.5), 0.1, np.log(15.0), 0.0])

    # power law alpha = 2: the model quantiles have a closed form
    q = pfa.model_quantiles("power_law", 2.0, None, xmin, 500)
    p = (np.arange(1, 501) - 0.5) / 500
    np.testing.assert_allclose(q, xmin / (1 - p), rtol=1e-6)

    # nonstationary power law over two years (1 fire at t = -1, 3 at t = +1): the
    # quantiles invert the mixture S(x) = 1/4 (x/xmin)^-(a1-1) + 3/4 (x/xmin)^-(a2-1)
    coef = np.array([np.log(1.0), 0.3])  # alpha = 1 + exp(0.3 t)
    q = pfa.mixture_quantiles("power_law", coef, [-1.0, 1.0, 1.0, 1.0], xmin, 400)
    a1, a2 = 1 + np.exp(-0.3), 1 + np.exp(0.3)
    surv = 0.25 * (q / xmin) ** -(a1 - 1) + 0.75 * (q / xmin) ** -(a2 - 1)
    # (1e-5: the mixture is not log-log linear between grid nodes, unlike a single power law)
    np.testing.assert_allclose(surv, (np.arange(400, 0, -1) - 0.5) / 400, rtol=1e-5)

    with pytest.raises(ValueError, match="out of sync"):
        pfa.plot_fit_qq(fits=fits_table.assign(n_fires=fits_table.n_fires + 1), classified=classified)


def test_fit_ccdf(fires, tmp_path):
    from matplotlib.colors import to_hex

    xmin = 6.45
    classified, fits_table, weight = _model_fits(fires)
    with pytest.warns(UserWarning, match="lognormal_excess .* no density"):
        fig = pfa.plot_fit_ccdf(fits=fits_table, classified=classified, save_figs=True)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title(loc="right") for ax in axes] == ["a", "b"]  # panel labels
    for ax in axes:
        lines = {ln.get_label(): ln for ln in ax.get_lines()}
        assert set(lines) == DRAWN_LINES | {"_empirical"}
        # empirical CCDF: black steps from 1 down to 1/n
        emp = lines.pop("_empirical")
        n = len(emp.get_ydata())
        assert to_hex(emp.get_color()) == "#000000" and emp.get_drawstyle() == "steps-pre"
        assert emp.get_ydata()[0] == 1.0 and emp.get_ydata()[-1] == pytest.approx(1 / n)
        # no model is black; the truncated power law takes the CCDF palette's indigo
        assert "#000000" not in {to_hex(ln.get_color()) for ln in lines.values()}
        assert to_hex(lines["_truncated_power_law:stationary"].get_color()) == "#332288"
        assert lines["_lognormal:stationary"].get_alpha() == pytest.approx(
            pfa.WEIGHT_ALPHA_FLOOR + (1 - pfa.WEIGHT_ALPHA_FLOOR) * weight[("stationary", "lognormal")])
        # power law alpha = 2 conditioned on X >= xmin: S(x) = xmin / x, drawn to twice the largest fire
        pl = lines["_power_law:stationary"]
        np.testing.assert_allclose(pl.get_ydata(), xmin / pl.get_xdata(), rtol=1e-6)
        assert pl.get_xdata()[-1] <= 2 * emp.get_xdata()[-1]
        ns_pl = lines["_power_law:ns_both"]  # the trend moves it off the stationary curve (own grid: interpolate)
        assert not np.allclose(np.interp(pl.get_xdata(), ns_pl.get_xdata(), ns_pl.get_ydata()), pl.get_ydata())
    legend = fig.legends[0].get_texts()
    assert [t.get_text() for t in legend if t.get_fontweight() == "bold"] == list(pfa.LEGEND_HEADERS)
    assert "Empirical CCDF" in {t.get_text() for t in legend}
    assert list((tmp_path / "figs").glob("*ccdf_fits_MTBS-EVT-physiognomy_nmin100_minfire6p45.png"))


def test_dist_comparison(tmp_path):
    names = {"power_law": ("alpha", None), "weibull": ("k", "lambda"), "lognormal": ("mu", "sigma")}
    aic = {  # (group, distribution, model) -> AIC
        **{("A", d, "stationary"): a for d, a in zip(names, (110.0, 100.0, 105.0))},
        ("A", "power_law", "ns_both"): 108.0,
        ("A", "weibull", "ns_both"): 99.0, ("A", "weibull", "ns_p1"): 97.0, ("A", "weibull", "ns_p2"): 101.0,
        ("A", "lognormal", "ns_both"): 102.0, ("A", "lognormal", "ns_p1"): 103.0, ("A", "lognormal", "ns_p2"): 96.0,
    }
    aic.update({("B",) + k[1:]: v + 1.0 for k, v in aic.items()})
    not_converged = ("B", "lognormal", "ns_both")
    rows = [{"classification": "EVT", "grouping": "physiognomy", "group": g, "distribution": d, "model": m,
             "aic": a, "n_fires": 1500, "xmin": 6.45, "p1_name": names[d][0], "p2_name": names[d][1],
             "loglik": -a / 2, "converged": (g, d, m) != not_converged}
            for (g, d, m), a in aic.items()]
    table = pd.DataFrame(rows)

    ns_aic = pfa.nonstationary_aic(table)
    assert set(ns_aic["model"]) == set(pfa.NS_MODELS) and len(ns_aic) == 13  # non-converged row dropped
    np.testing.assert_allclose(ns_aic.groupby(["group", "model"])["aic_weight_conditional"].sum(), 1.0)
    np.testing.assert_allclose(ns_aic.groupby("group")["aic_weight_pooled"].sum(), 1.0)
    best = ns_aic[ns_aic["delta_aic_pooled"] == 0]
    assert list(zip(best.group, best.distribution, best.model)) == [("A", "lognormal", "ns_p2"),
                                                                     ("B", "lognormal", "ns_p2")]
    cond_best = ns_aic[(ns_aic.group == "A") & (ns_aic.delta_aic_conditional == 0)]
    assert dict(zip(cond_best.model, cond_best.distribution)) == {
        "ns_both": "weibull", "ns_p1": "weibull", "ns_p2": "lognormal"}

    def containers(ax):
        return {c.get_label(): c for c in ax.containers}

    def centres(container):
        return [p.get_x() + p.get_width() / 2 for p in container]

    def legend_texts(fig):
        return [t.get_text() for t in fig.legends[0].get_texts()]

    # stationary: FAMILY_ORDER (not table order), black bars, red outline on the lowest AIC (weibull, x = 0)
    fig, axes = pfa.plot_dist_comparison(table, "aic", save_figs=True)
    bars = containers(axes[0])
    assert len(axes) == 2 and len(bars["_stationary"]) == 3
    assert {p.get_facecolor() for p in bars["_stationary"]} == {(0.0, 0.0, 0.0, 1.0)}
    np.testing.assert_allclose(centres(bars["_highlight"]), [0.0])
    assert legend_texts(fig) == ["Lowest AIC"]
    assert [t.get_text() for t in axes[0].get_xticklabels()] == ["Weibull", "Lognormal", "Power law"]
    assert axes[0].get_title(loc="left") == "A (n = 1,500)"
    assert [ax.get_title(loc="right") for ax in axes] == ["a", "b"]  # panel labels
    assert axes[0].get_ylim() == axes[1].get_ylim()  # shared y-axis ...
    assert axes[1].yaxis.get_tick_params().get("labelleft") is False  # ... labelled on the left only
    assert axes[0].yaxis.get_tick_params().get("labelleft", True)

    # nonstationary, conditional: one-parameter family centred, best per model, NC in group B
    fig, axes = pfa.plot_dist_comparison(table, "aic_weight", model="nonstationary", ylim=(0, 1))
    bars, w = containers(axes[0]), 0.8 / 3
    assert [len(bars[k]) for k in ("_ns_both", "_ns_p1", "_ns_p2", "_highlight")] == [3, 2, 2, 3]
    np.testing.assert_allclose(centres(bars["_ns_both"]), [0 - w, 1 - w, 2.0])
    assert [t.get_text() for t in axes[0].get_xticklabels()] == [  # same order as stationary
        r"Weibull ($k$, $\lambda$)", r"Lognormal ($\mu$, $\sigma$)", r"Power law ($\alpha$)"]
    assert fig.get_supylabel() == "AIC weight (within model)"
    assert "NC" not in [t.get_text() for t in axes[0].texts]
    assert [t.get_text() for t in axes[1].texts].count("NC") == 1
    assert legend_texts(fig)[-2:] == ["Highest AIC weight within each model", "NC: did not converge"]

    # nonstationary, pooled: a single best bar (lognormal, second parameter)
    fig, axes = pfa.plot_dist_comparison(table, "aic_weight", model="nonstationary", aic_scope="pooled",
                                         groups="A", save_figs=True)
    np.testing.assert_allclose(centres(containers(axes[0])["_highlight"]), [1 + w])
    assert fig.get_supylabel() == "AIC weight (across nonstationary models)"
    assert legend_texts(fig)[-1] == "Highest AIC weight"
    pngs = sorted(p.name.split("-", 3)[-1] for p in (tmp_path / "figs").glob("*.png"))
    assert pngs == ["dist_comparison_EVT-physiognomy_nonstationary-pooled_aic-weight_A_minfire6p45.png",
                    "dist_comparison_EVT-physiognomy_stationary_aic_minfire6p45.png"]

    # all models, pooled: the stationary fits compete with the nonstationary ones
    all_aic = pfa.model_aic(table)
    assert set(all_aic["model"]) == set(pfa.ALL_MODELS)
    np.testing.assert_allclose(all_aic.groupby("group")["aic_weight_pooled"].sum(), 1.0)
    fig, axes = pfa.plot_dist_comparison(table, "aic_weight", model="all", aic_scope="pooled", groups="A")
    bars = containers(axes[0])
    assert [len(bars[k]) for k in ("_stationary", "_ns_both", "_ns_p1", "_ns_p2", "_highlight")] == [3, 3, 2, 2, 1]
    assert {p.get_facecolor() for p in bars["_stationary"]} == {(1.0, 1.0, 1.0, 1.0)}  # hollow
    np.testing.assert_allclose(centres(bars["_stationary"]), [-0.3, 0.7, 1.9])  # bars 0.2 wide; power law has 2
    np.testing.assert_allclose(centres(bars["_highlight"]), [1.3])  # lognormal ns_p2 (AIC 96) beats all
    assert fig.get_supylabel() == "AIC weight (across all models)"
    assert legend_texts(fig)[0] == "Stationary"
    is_a_weibull = (table.group == "A") & (table.model == "stationary") & (table.distribution == "weibull")
    better = table.assign(aic=np.where(is_a_weibull, 90.0, table.aic))  # now a stationary fit wins
    fig, axes = pfa.plot_dist_comparison(better, "aic_weight", model="all", aic_scope="pooled", groups="A")
    np.testing.assert_allclose(centres(containers(axes[0])["_highlight"]), [-0.3])

    with pytest.raises(KeyError):
        pfa.plot_dist_comparison(table, "no_such_column")


def test_dataset_comparison():
    names = {"power_law": "alpha", "weibull": "k", "lognormal": "mu"}

    def run(aics, n_fires, groups=("A", "B"), drop=()):
        rows = [{"group": g, "distribution": d, "model": "stationary", "aic": a, "n_fires": n_fires,
                 "p1_name": names[d], "converged": (g, d) not in drop}
                for g in groups for d, a in zip(names, aics)]
        rows.append({**rows[0], "model": "ns_both", "aic": 0.0})  # not stationary: ignored
        return pd.DataFrame(rows)

    run1 = run((110.0, 100.0, 105.0), 1500)
    run2 = run((115.0, 110.0, 105.0), 2000, groups=("A", "B", "C"), drop={("A", "lognormal")})
    fig, axes = pfa.plot_dataset_comparison([run1, run2], "aic", labels=["6.45", "4.5"], series_noun="threshold")

    assert len(axes) == 3 and [ax.get_title(loc="right") for ax in axes] == ["a", "b", "c"]
    assert [ax.get_title(loc="left") for ax in axes] == ["A (n = 1,500, 2,000)", "B (n = 1,500, 2,000)",
                                                         "C (n = –, 2,000)"]
    assert axes[0].get_ylim() == axes[2].get_ylim()
    assert axes[2].yaxis.get_tick_params().get("labelleft") is False
    assert [t.get_text() for t in axes[0].get_xticklabels()] == ["Weibull", "Lognormal", "Power law"]

    def highlight_centres(ax):
        bars = {c.get_label(): c for c in ax.containers}["_highlight"]
        return [p.get_x() + p.get_width() / 2 for p in bars]

    # lowest AIC per run, at x = family index -/+ 0.2 for run 1 / run 2
    np.testing.assert_allclose(highlight_centres(axes[1]), [-0.2, 1.2])  # weibull (run 1), lognormal (run 2)
    np.testing.assert_allclose(highlight_centres(axes[0]), [-0.2, 0.2])  # run 2's lognormal is NC: weibull
    assert [t.get_text() for t in axes[0].texts].count("NC") == 1
    assert len({c.get_label(): c for c in axes[2].containers}["_data1"]) == 3  # group C: run 2 only
    assert "_data0" not in {c.get_label() for c in axes[2].containers}
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "6.45", "4.5", "Lowest AIC within each threshold", "NC: did not converge"]
