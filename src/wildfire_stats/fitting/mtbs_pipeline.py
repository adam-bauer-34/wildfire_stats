"""Classify MTBS fires, group them, and fit stationary + nonstationary distributions per group.

This is the engine behind the ``fit-mtbs-dataset`` command (``wildfire_stats.main``).

Steps:

1. ``load_classified_mtbs``: every MTBS fire (not size-filtered) with its EVT or
   static-MODIS land-cover class, cached as a CSV in ``logged_output`` so the slow
   raster step runs once and works for any minimum fire size.
2. ``prepare_groups``: keep fires >= ``min_fire_size`` and groups with >=
   ``min_fire_count`` such fires.
3. ``fit_group``: static wfpl fits (8 families, bootstrap SEs) and the corrected
   nonstationary fits (``fitting.nonstationary``, 6 families x modes). The stretched
   exponential is not fit (see ``EXCLUDED_FAMILIES``).
4. ``build_results_table``: one tidy row per group x distribution x model.

The statistics are explained in ``docs/nonstationary_fitting_methods.md``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from wildfire_stats import config as cfg
from wildfire_stats.fitting import nonstationary as ns

# CLI grouping name -> column, per classification dataset. Add sub-levels here.
GROUPINGS = {
    "EVT": {"physiognomy": "EVT_PHYS", "vegname": "EVT_NAME", "lifeform": "EVT_LF"},
    "MODIS": {"igbp": "modis_class_static"},
}

# Labels that mean "no class" and are never fit as a group.
EXCLUDED_LABELS = {"Fill-NoData", "Unknown", "", "nan"}

MTBS_SHAPEFILE = "S_USA.MTBS_BURN_AREA_BOUNDARY.shp"
MTBS_KEEP_COLUMNS = ["FIRE_ID", "FIRE_NAME", "FIRE_TYPE", "year", "area_km2", "LATITUDE", "LONGITUDE"]
EVT_ATTRIBUTE_COLUMNS = ["EVT_NAME", "EVT_LF", "EVT_PHYS", "EVT_GP_N"]

# Families never fit by this pipeline. The stretched exponential,
# exp[-(lambda x)^beta], is the Weibull exp[-(x/lambda_W)^k] with beta = k and
# lambda = 1/lambda_W: fitting both double-counts one model in the AIC weights,
# and where the likelihood is flat the two optimizers stop at different points.
EXCLUDED_FAMILIES = frozenset({"stretched_exponential"})

# Static wfpl families fit per group and their parameter names (wfpl parameter1_name / parameter2_name).
STATIC_PARAM_NAMES = {
    "power_law": ("alpha",),
    "exponential": ("lambda",),
    "truncated_power_law": ("alpha", "lambda"),
    "lognormal": ("mu", "sigma"),
    "lognormal_excess": ("mu", "sigma"),
    "weibull": ("k", "lambda"),
    "weibull_excess": ("k", "lambda"),
    "generalized_pareto": ("xi", "sigma"),
}

MODEL_NAMES = {"both": "ns_both", "p1_only": "ns_p1", "p2_only": "ns_p2"}

RESULT_COLUMNS = [
    "classification", "grouping", "group", "n_fires", "xmin",
    "year_min", "year_max", "n_years", "year_center", "trend_unit_years",
    "distribution", "model", "n_params", "p1_name", "p2_name",
    "p1", "p1_se", "p1_ci_lo", "p1_ci_hi",
    "p2", "p2_se", "p2_ci_lo", "p2_ci_hi",
    "p1_trend", "p1_trend_se", "p1_trend_ci_lo", "p1_trend_ci_hi", "p1_trend_sig", "p1_trend_sig_robust",
    "p2_trend", "p2_trend_se", "p2_trend_ci_lo", "p2_trend_ci_hi", "p2_trend_sig", "p2_trend_sig_robust",
    "p1_at_year_min", "p1_at_year_max", "p2_at_year_min", "p2_at_year_max",
    "loglik", "aic", "bic", "delta_loglik", "is_best", "delta_aic", "aic_weight", "delta_aic_group",
    "delta_loglik_static", "reduces_to",
    "lr_stat", "lr_df", "lr_pvalue",
    "n_boot_ok", "converged", "at_bound",
]


def _wfpl():
    """Import the vendored powerlaw fork, undoing its stderr redirect (HANDOFF 4.3)."""
    from wildfire_stats.fitting import powerlaw as wfpl

    sys.stderr = sys.__stderr__
    return wfpl


# ---------------------------------------------------------------------------
# 1. Classified fire table (cached)
# ---------------------------------------------------------------------------


def classification_cache_path(classification: str, region=None, evt_year=None) -> Path:
    from wildfire_stats.data import io as dio

    P = cfg.load_paths()
    tag = dio.mtbs_tag(region)
    if classification == "EVT":
        label = f"evt{cfg.resolve(evt_year, 'evt_year')}"
    elif classification == "MODIS":
        label = "modis_static"
    else:
        raise ValueError(f"classification must be one of {list(GROUPINGS)}, got {classification!r}")
    return P.logged_output / f"{tag}_classified_{label}_allfires.csv"


def load_classified_mtbs(classification: str, region=None, evt_year=None, reclassify=False,
                         verbose=True) -> pd.DataFrame:
    """All MTBS fires (region, capped at ``mtbs_max_year``) with land-cover classes.

    Reads the CSV cache if present (unless ``reclassify``); otherwise classifies
    from the rasters (slow) and writes the cache.
    """
    path = classification_cache_path(classification, region, evt_year)
    if path.exists() and not reclassify:
        if verbose:
            print(f"Reading cached classification: {path}")
        return pd.read_csv(path, low_memory=False)

    from wildfire_stats.data import io as dio

    P = cfg.load_paths()
    if verbose:
        print(f"No cache at {path}; classifying every MTBS fire with {classification} (slow).")
    gdf = dio.load_mtbs(P.mtbs / MTBS_SHAPEFILE, region=region)
    gdf = gdf.rename(columns={"YEAR": "year", "AREA_SQKM": "area_km2"})

    if classification == "EVT":
        gdf = _classify_evt(gdf, cfg.resolve(evt_year, "evt_year"))
        class_cols = ["EVT_class"] + EVT_ATTRIBUTE_COLUMNS
    else:
        gdf = _classify_modis_static(gdf)
        class_cols = ["modis_class_static"]

    keep = [c for c in MTBS_KEEP_COLUMNS if c in gdf.columns] + class_cols
    df = pd.DataFrame(gdf[keep])
    os.makedirs(path.parent, exist_ok=True)
    df.to_csv(path, index=False)
    if verbose:
        print(f"Saved classification cache: {path} ({len(df)} fires)")
    return df


def _classify_evt(gdf, evt_year):
    from wildfire_stats.data import classification as dcls
    from wildfire_stats.data import io as dio

    P = cfg.load_paths()
    root = P.evt / str(evt_year)
    out = dcls.classify_with_evt(
        fires_gdf=gdf,
        conus_raster_path=root / "Tif" / f"LF{evt_year}_EVT_CONUS.tif",
        alaska_raster_path=root / "Tif" / f"LF{evt_year}_EVT_AK.tif",
        column_name="EVT_class",
    )
    attrs = dio.load_evt_attributes(root / f"LF{evt_year}_EVT.csv")
    attrs = attrs[["VALUE"] + EVT_ATTRIBUTE_COLUMNS].copy()
    attrs["VALUE"] = attrs["VALUE"].astype("Int64")
    out["EVT_class"] = pd.array(out["EVT_class"], dtype="Float64").round().astype("Int64")
    merged = out.merge(attrs, how="left", left_on="EVT_class", right_on="VALUE").drop(columns="VALUE")
    merged.index = out.index
    return merged


def _classify_modis_static(gdf):
    import glob
    import re

    from wildfire_stats.data import classification as dcls
    from wildfire_stats.data import rasters as drast

    P = cfg.load_paths()
    tile_dir = P.logged_output / "static_modis_tiles"
    tiles = {}
    for f in sorted(glob.glob(str(tile_dir / "static_modis_mode_h*v*.tif"))):
        m = re.search(r"h\d{2}v\d{2}", os.path.basename(f))
        if m:
            tiles[m.group()] = f
    if not tiles:
        print("No static MODIS tiles found; building them (slow).")
        tiles = drast.build_static_modis_tiles(drast.index_modis_by_year(P.modis / "GeoTIFF"))
    return dcls.classify_with_static(gdf, tiles)


# ---------------------------------------------------------------------------
# 2. Groups
# ---------------------------------------------------------------------------


def prepare_groups(df, group_col, min_fire_size, min_fire_count):
    """Filter to ``area_km2 >= min_fire_size`` and labelled fires; split groups by count.

    Returns:
        ``(df_filtered, kept, skipped)`` where ``kept`` / ``skipped`` map group ->
        number of fires >= ``min_fire_size`` (sorted by name).
    """
    if group_col not in df.columns:
        raise KeyError(f"column {group_col!r} not in the classified fire table")
    out = df[(df["area_km2"] >= min_fire_size) & df[group_col].notna()].copy()
    out[group_col] = out[group_col].astype(str).str.strip()
    out = out[~out[group_col].isin(EXCLUDED_LABELS)]
    counts = out[group_col].value_counts().sort_index()
    kept = {str(g): int(n) for g, n in counts.items() if n >= min_fire_count}
    skipped = {str(g): int(n) for g, n in counts.items() if n < min_fire_count}
    return out, kept, skipped


# ---------------------------------------------------------------------------
# 3. Fits for one group
# ---------------------------------------------------------------------------


def static_logliks(data, xmin) -> dict:
    """Total tail log-likelihood of each ``STATIC_PARAM_NAMES`` family (as in ``likelihood_matrix_and_best``)."""
    wfpl = _wfpl()
    fit = wfpl.Fit(data, xmin=xmin)
    totals = {}
    for name in sorted(STATIC_PARAM_NAMES):
        try:
            totals[name] = float(np.sum(getattr(fit, name).loglikelihoods(fit.data)))
        except Exception:
            totals[name] = -np.inf
    return totals


def fit_group(task: dict) -> dict:
    """Static + nonstationary fits for one group. ``task`` is a plain dict (picklable)."""
    wfpl = _wfpl()
    group, x, t = task["group"], np.asarray(task["x"]), np.asarray(task["t"])
    xmin, seed = task["xmin"], task["seed"]
    t0 = time.time()
    print(f"[{group}] n={len(x)}: static fits (R={task['r_boot_static']})", flush=True)
    params = wfpl.summarize_parameters_bootstrap(x, R=task["r_boot_static"], xmin=xmin, random_state=seed,
                                                 distributions=list(STATIC_PARAM_NAMES))
    logliks = static_logliks(x, xmin)

    nonstat = {}
    # fi indexes the full ns.FAMILIES so each family keeps the seed it had before exclusions
    for fi, family in enumerate(ns.FAMILIES):
        if family in EXCLUDED_FAMILIES:
            continue
        print(f"[{group}] nonstationary {family} (R={task['r_boot_ns']})", flush=True)
        static_params = {}
        if family in params.index:
            names = STATIC_PARAM_NAMES[family]
            static_params = {names[0]: params.loc[family, "p1"]}
            if len(names) > 1:
                static_params[names[1]] = params.loc[family, "p2"]
        try:
            nonstat[family] = ns.fit_family(
                family, x, t, xmin=xmin, static_params=static_params,
                r_boot=task["r_boot_ns"], seed=(seed, task["group_index"], fi),
            )
        except Exception as e:  # keep the run going; recorded as missing rows
            print(f"[{group}] {family} failed: {e!r}", flush=True)
    print(f"[{group}] done in {time.time() - t0:.0f} s", flush=True)
    return {"group": group, "static_params": params, "static_logliks": logliks, "nonstationary": nonstat}


# ---------------------------------------------------------------------------
# 4. Results table
# ---------------------------------------------------------------------------


def _static_rows(res, z):
    params, logliks = res["static_params"], res["static_logliks"]
    rows = []
    for family in params.index:
        names = STATIC_PARAM_NAMES.get(family, ("p1", "p2"))
        row = {"distribution": family, "model": "stationary", "n_params": len(names),
               "p1_name": names[0], "p2_name": names[1] if len(names) > 1 else None,
               "loglik": logliks.get(family, np.nan),
               "reduces_to": params.loc[family, "reduces_to"] if isinstance(params.loc[family, "reduces_to"], str) else None,
               "p1_trend_sig": 0, "p2_trend_sig": 0, "converged": True}
        for j in (1, 2):
            if j > len(names):
                continue
            p, se = float(params.loc[family, f"p{j}"]), float(params.loc[family, f"p{j}_se"])
            row.update({f"p{j}": p, f"p{j}_se": se, f"p{j}_ci_lo": p - z * se, f"p{j}_ci_hi": p + z * se})
        rows.append(row)
    return rows


def _nonstationary_rows(res, t_min, t_max, z):
    rows = []
    for family, fits in res["nonstationary"].items():
        names = ns.FAMILY_PARAMS[family]
        ll0 = fits["stationary"]["loglik"]
        k0 = fits["stationary"]["k"]
        summaries = {}
        for mode, r in fits.items():
            if mode == "stationary":
                continue
            s = ns.natural_summary(family, r, t_min, t_max, z)
            summaries[mode] = s
            lr = max(0.0, 2.0 * (r["loglik"] - ll0)) if np.isfinite(r["loglik"]) and np.isfinite(ll0) else np.nan
            dof = r["k"] - k0
            row = {"distribution": family, "model": MODEL_NAMES[mode], "n_params": r["k"],
                   "p1_name": names[0], "p2_name": names[1] if len(names) > 1 else None,
                   "loglik": r["loglik"], "lr_stat": lr, "lr_df": dof,
                   "lr_pvalue": float(chi2.sf(lr, dof)) if np.isfinite(lr) else np.nan,
                   "n_boot_ok": r["n_boot_ok"], "converged": r["converged"], "at_bound": r["at_bound"]}
            for j in range(1, len(names) + 1):
                for key in ("", "_se", "_ci_lo", "_ci_hi", "_trend", "_trend_se", "_trend_ci_lo",
                            "_trend_ci_hi", "_trend_sig"):
                    row[f"p{j}{key}"] = s[f"p{j}{key}"]
                row[f"p{j}_at_year_min"] = s[f"p{j}_at_t_min"]
                row[f"p{j}_at_year_max"] = s[f"p{j}_at_t_max"]
            rows.append(row)
        # summarize_fits' rule: a slope counts only if significant in the joint fit
        # and in the matching single-parameter fit (1-parameter families: joint fit only).
        for row in rows:
            if row["distribution"] != family or row["model"] != "ns_both":
                continue
            s_both = summaries["both"]
            for j, single in ((1, "p1_only"), (2, "p2_only")):
                if j > len(names):
                    continue
                if single in summaries:
                    row[f"p{j}_trend_sig_robust"] = int(s_both[f"p{j}_trend_sig"] and summaries[single][f"p{j}_trend_sig"])
                else:
                    row[f"p{j}_trend_sig_robust"] = int(s_both[f"p{j}_trend_sig"])
    return rows


def build_results_table(results: list, info: dict) -> pd.DataFrame:
    """Tidy table (``RESULT_COLUMNS``) from ``fit_group`` outputs; ``info`` holds group metadata."""
    z = cfg.get("ci_z")
    unit = info["trend_unit_years"]
    frames = []
    for res in results:
        g = info["groups"][res["group"]]
        t_min = (g["year_min"] - info["year_center"]) / unit
        t_max = (g["year_max"] - info["year_center"]) / unit
        df = pd.DataFrame(_static_rows(res, z) + _nonstationary_rows(res, t_min, t_max, z))
        if df.empty:
            continue
        n = g["n_fires"]
        df["aic"] = 2 * df["n_params"] - 2 * df["loglik"]
        df["bic"] = df["n_params"] * np.log(n) - 2 * df["loglik"]
        by_model = df.groupby("model")
        df["delta_loglik"] = by_model["loglik"].transform("max") - df["loglik"]
        df["is_best"] = df["delta_loglik"] == 0
        df["delta_aic"] = df["aic"] - by_model["aic"].transform("min")
        w = np.exp(-0.5 * df["delta_aic"])
        df["aic_weight"] = w / w.groupby(df["model"]).transform("sum")
        df["delta_aic_group"] = df["aic"] - df["aic"].min()
        static_delta = df.loc[df["model"] == "stationary"].set_index("distribution")["delta_loglik"]
        df["delta_loglik_static"] = df["distribution"].map(static_delta)
        df["classification"] = info["classification"]
        df["grouping"] = info["grouping"]
        df["group"] = res["group"]
        df["xmin"] = info["xmin"]
        df["year_center"] = info["year_center"]
        df["trend_unit_years"] = unit
        for key in ("n_fires", "year_min", "year_max", "n_years"):
            df[key] = g[key]
        if "n_boot_ok" in df:
            df.loc[df["model"] == "stationary", "n_boot_ok"] = info["r_boot_static"]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    table = pd.concat(frames, ignore_index=True).reindex(columns=RESULT_COLUMNS)
    order = {"stationary": 0, "ns_both": 1, "ns_p1": 2, "ns_p2": 3}
    table["_m"] = table["model"].map(order)
    table = table.sort_values(["group", "_m", "delta_loglik", "distribution"]).drop(columns="_m")
    for col in ("p1_trend_sig", "p2_trend_sig", "p1_trend_sig_robust", "p2_trend_sig_robust", "lr_df"):
        table[col] = table[col].astype("Int64")
    return table.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def output_stem(classification, grouping, region=None, min_fire_count=100) -> str:
    from wildfire_stats.data import io as dio

    return f"{dio.mtbs_tag(region)}_{classification.lower()}_{grouping}_{dio.minfire_tag()}_nmin{min_fire_count}"


def _git_info():
    root = cfg.REPO_ROOT
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def save_outputs(table, raw, meta, out_dir, stem) -> dict:
    from wildfire_stats.data import io as dio

    out_dir = Path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    paths = {"csv": out_dir / f"{stem}.csv", "json": out_dir / f"{stem}.json", "pkl": out_dir / f"{stem}.pkl"}
    table.to_csv(paths["csv"], index=False)
    with open(paths["json"], "w") as f:
        json.dump(meta, f, indent=2, default=str)
    dio.save_pickle({"meta": meta, "results": raw}, paths["pkl"], verbose=False)
    for p in paths.values():
        print(f"Saved {p}")
    return paths


def print_summary(table: pd.DataFrame) -> None:
    """Best stationary family per group and the robust significant trends."""
    if table.empty:
        print("No groups were fit.")
        return
    best = table[(table["model"] == "stationary") & table["is_best"]]
    print("\nBest stationary fit (max log-likelihood) per group:")
    print(best[["group", "n_fires", "distribution", "p1_name", "p1", "p2_name", "p2"]].to_string(index=False))
    sig = table[(table["model"] == "ns_both")
                & ((table["p1_trend_sig_robust"].fillna(0) == 1) | (table["p2_trend_sig_robust"].fillna(0) == 1))]
    print("\nRobust significant trends (ns_both; per decade at the mean year):")
    if sig.empty:
        print("  none")
    else:
        cols = ["group", "distribution", "delta_loglik_static", "p1_name", "p1_trend", "p1_trend_sig_robust",
                "p2_name", "p2_trend", "p2_trend_sig_robust", "lr_pvalue"]
        print(sig[cols].to_string(index=False))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_fit_mtbs_dataset(classification="EVT", grouping=None, min_fire_size=None, min_fire_count=100,
                         save_output=True, r_boot=None, n_jobs=1, reclassify=False, region=None,
                         classified=None):
    """Classify, group and fit MTBS fires; return ``(table, meta)``.

    Args mirror the CLI. ``r_boot`` overrides both ``static_R_boot`` and
    ``timevary_R_boot``. ``classified`` (a DataFrame) skips loading/classifying
    (used by tests).
    """
    classification = classification.upper()
    if grouping is None:
        grouping = next(iter(GROUPINGS[classification]))
    group_col = GROUPINGS[classification][grouping]

    if min_fire_size is not None:
        cfg.set_overrides(min_fire=float(min_fire_size))
    xmin = float(cfg.get("min_fire"))
    unit = cfg.get("trend_unit_years")
    seed = int(cfg.get("random_seed"))
    r_boot_static = int(cfg.resolve(r_boot, "static_R_boot"))
    r_boot_ns = int(cfg.resolve(r_boot, "timevary_R_boot"))
    if min(r_boot_static, r_boot_ns) < 2:
        raise ValueError("bootstrap replicates must be >= 2 (standard errors need at least two)")

    df = classified if classified is not None else load_classified_mtbs(classification, region, reclassify=reclassify)
    df, kept, skipped = prepare_groups(df, group_col, xmin, min_fire_count)
    df = df[df[group_col].isin(kept)]
    print(f"{classification}/{grouping} ({group_col}): {len(kept)} groups with >= {min_fire_count} fires "
          f">= {xmin:g} km^2; {len(skipped)} groups skipped.")
    if not kept:
        meta = {"groups_fit": {}, "groups_skipped": skipped}
        return pd.DataFrame(columns=RESULT_COLUMNS), meta

    year_center = float(df["year"].mean())
    groups_info, tasks = {}, []
    for gi, (group, sub) in enumerate(sorted(df.groupby(group_col), key=lambda kv: kv[0])):
        years = sub["year"].to_numpy()
        groups_info[group] = {"n_fires": int(len(sub)), "year_min": int(years.min()),
                              "year_max": int(years.max()), "n_years": int(len(np.unique(years)))}
        tasks.append({"group": group, "group_index": gi, "x": sub["area_km2"].to_numpy(dtype=float),
                      "t": (years - year_center) / unit, "xmin": xmin, "seed": seed,
                      "r_boot_static": r_boot_static, "r_boot_ns": r_boot_ns})

    t0 = time.time()
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_worker_init,
                                 initargs=(dict(cfg._OVERRIDES),)) as pool:
            results = list(pool.map(fit_group, tasks))
    else:
        results = [fit_group(task) for task in tasks]

    info = {"classification": classification, "grouping": grouping, "xmin": xmin, "year_center": year_center,
            "trend_unit_years": unit, "groups": groups_info, "r_boot_static": r_boot_static}
    table = build_results_table(results, info)

    meta = {
        "command": "fit-mtbs-dataset",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1),
        "git": _git_info(),
        "args": {"classification": classification, "grouping": grouping, "group_column": group_col,
                 "min_fire_size": xmin, "min_fire_count": min_fire_count, "save_output": save_output,
                 "r_boot": r_boot, "n_jobs": n_jobs, "reclassify": reclassify},
        "settings": {"mtbs_region": cfg.resolve(region, "mtbs_region"), "mtbs_max_year": cfg.get("mtbs_max_year"),
                     "evt_year": cfg.get("evt_year") if classification == "EVT" else None,
                     "static_R_boot": r_boot_static, "timevary_R_boot": r_boot_ns, "random_seed": seed,
                     "prior_weight": cfg.get("prior_weight"), "ci_z": cfg.get("ci_z"),
                     "trend_unit_years": unit, "year_center": year_center,
                     "static_families": sorted(STATIC_PARAM_NAMES),
                     "nonstationary_families": [f for f in ns.FAMILIES if f not in EXCLUDED_FAMILIES],
                     "nonstationary_config": ns.load_nonstationary_config()},
        "n_fires_fit": int(len(df)),
        "groups_fit": groups_info,
        "groups_skipped": skipped,
        "notes": [
            "Trends (p*_trend) are per trend_unit_years at year_center, natural units; see "
            "docs/nonstationary_fitting_methods.md.",
            "delta_loglik / delta_aic / aic_weight are within (group, model); delta_aic_group is across all rows "
            "of the group.",
            "Static *_excess families carry HANDOFF 4d (fit/score mismatch); their static likelihoods are "
            "unfairly low.",
            "stretched_exponential is not fit: it is the Weibull with beta = k and lambda = 1/lambda_W.",
        ],
    }
    if save_output:
        stem = output_stem(classification, grouping, region, min_fire_count)
        raw = {r["group"]: r for r in results}
        meta["outputs"] = {k: str(v) for k, v in
                           save_outputs(table, raw, meta, cfg.load_paths().output / "fits", stem).items()}
    else:
        print_summary(table)
    return table, meta


def _worker_init(overrides):
    """Re-apply ``set_overrides`` (e.g. min_fire) in worker processes."""
    cfg.clear_overrides()
    if overrides:
        cfg.set_overrides(**overrides)
    _wfpl()
