"""Tests for the fit-mtbs-dataset CLI (wildfire_stats.main) and its pipeline."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from wildfire_stats import config as wcfg
from wildfire_stats import main as cli
from wildfire_stats.fitting import mtbs_pipeline as mp


@pytest.fixture
def fast_de(isolated_config):
    (isolated_config / "diff_evo.yaml").write_text(yaml.safe_dump({
        "main": {"strategy": "best1bin", "maxiter": 60, "popsize": 6, "polish": False,
                 "seed": 42, "updating": "deferred", "workers": 1, "init": "latinhypercube"},
        "bootstrap": {"maxiter": 30, "popsize": 5, "polish": False, "seed": None,
                      "updating": "deferred", "workers": 1},
    }))
    return isolated_config


def fake_classified(seed=0):
    """Classified-fire table like the cache: two big EVT lifeforms, one small, one no-data."""
    rng = np.random.default_rng(seed)
    rows = []
    for label, n in (("Shrub", 400), ("Tree", 300), ("Herb", 40), ("Fill-NoData", 200)):
        rows.append(pd.DataFrame({
            "FIRE_ID": [f"{label[:2]}{i}" for i in range(n)],
            "year": rng.integers(1984, 2023, n),
            "area_km2": np.exp(rng.normal(2.0, 1.3, n)) + 0.1,
            "EVT_LF": label,
            "EVT_PHYS": "Shrubland",
            "EVT_NAME": f"{label} type",
        }))
    return pd.concat(rows, ignore_index=True)


def parse(argv):
    parser = cli.build_parser()
    args = parser.parse_args(argv)
    cli._validate_fit_args(parser, args)
    return args


def test_defaults():
    args = parse(["fit-mtbs-dataset"])
    assert args.classification == "EVT"
    assert args.grouping == "physiognomy"
    assert args.min_fire_size is None          # resolved from the yaml in the pipeline
    assert args.min_fire_count == 100
    assert args.save_output is True


def test_modis_grouping_and_case():
    args = parse(["fit-mtbs-dataset", "--classification", "modis"])
    assert (args.classification, args.grouping) == ("MODIS", "igbp")
    assert parse(["fit-mtbs-dataset", "--no-save_output"]).save_output is False


@pytest.mark.parametrize("argv", [
    ["--classification", "MODIS", "--grouping", "vegname"],
    ["--grouping", "igbp"],
    ["--classification", "GFA"],
    ["--r_boot", "1"],
    ["--min_fire_size", "0"],
])
def test_invalid_args_rejected(argv):
    with pytest.raises(SystemExit):
        parse(["fit-mtbs-dataset", *argv])


def test_groupings_cover_cli_choices():
    for classification, options in mp.GROUPINGS.items():
        for grouping, col in options.items():
            assert parse(["fit-mtbs-dataset", "--classification", classification,
                          "--grouping", grouping]).grouping == grouping
            assert isinstance(col, str)


def test_prepare_groups_filters_size_label_and_count():
    df = fake_classified()
    out, kept, skipped = mp.prepare_groups(df, "EVT_LF", 6.45, 100)
    assert (out["area_km2"] >= 6.45).all()
    assert "Fill-NoData" not in kept and "Fill-NoData" not in skipped
    assert set(kept) == {"Shrub", "Tree"}
    assert "Herb" in skipped


def test_bootstrap_subset_matches_full_fit():
    """Fitting fewer families leaves the others' estimates and SEs unchanged."""
    x = fake_classified().query("EVT_LF == 'Shrub'")["area_km2"].to_numpy()
    full = mp._wfpl().summarize_parameters_bootstrap(x, R=3, xmin=6.45, random_state=0)
    names = ["power_law", "weibull"]
    sub = mp._wfpl().summarize_parameters_bootstrap(x, R=3, xmin=6.45, random_state=0, distributions=names)
    cols = ["p1", "p1_se", "p2", "p2_se"]
    pd.testing.assert_frame_equal(sub[cols], full.loc[names, cols])
    assert "stretched_exponential" not in mp.STATIC_PARAM_NAMES
    with pytest.raises(ValueError):
        mp._wfpl().summarize_parameters_bootstrap(x, R=2, xmin=6.45, distributions=["gamma"])


def test_end_to_end_writes_outputs(fast_de, monkeypatch):
    monkeypatch.setattr(mp, "load_classified_mtbs", lambda *a, **k: fake_classified())
    # keep the test fast; stretched_exponential is listed to check that it is skipped
    monkeypatch.setattr(mp.ns, "FAMILIES", ("lognormal", "stretched_exponential", "power_law"))
    cli.main(["fit-mtbs-dataset", "--grouping", "lifeform", "--min_fire_size", "5",
              "--min_fire_count", "100", "--r_boot", "2"])

    out_dir = wcfg.load_paths().output / "fits"
    stem = "mtbs_all_evt_lifeform_minfire5_nmin100"
    table = pd.read_csv(out_dir / f"{stem}.csv")
    meta = json.loads((out_dir / f"{stem}.json").read_text())
    assert (out_dir / f"{stem}.pkl").exists()

    assert list(table.columns) == mp.RESULT_COLUMNS
    assert set(table["group"]) == {"Shrub", "Tree"}
    assert (table["xmin"] == 5).all()
    assert set(table["model"]) == {"stationary", "ns_both", "ns_p1", "ns_p2"}
    # 8 static families (no stretched exponential) + lognormal (3 modes) + power_law (1 mode) per group
    assert len(table) == 2 * (8 + 3 + 1)
    assert "stretched_exponential" not in set(table["distribution"])
    assert "stretched_exponential" not in meta["settings"]["nonstationary_families"]
    ns_rows = table[table["model"] != "stationary"]
    assert set(ns_rows["p1_trend_sig"].dropna().unique()) <= {0, 1}
    assert set(ns_rows["distribution"]) == {"lognormal", "power_law"}
    stat = table[table["model"] == "stationary"]
    assert (stat.groupby("group")["delta_loglik"].min() == 0).all()
    both = ns_rows[ns_rows["model"] == "ns_both"]
    assert both["p1_trend_sig_robust"].notna().all()
    assert (both["lr_pvalue"].between(0, 1)).all()
    assert meta["args"]["min_fire_count"] == 100
    assert meta["groups_skipped"] == {"Herb": int((fake_classified().query("EVT_LF == 'Herb'")["area_km2"] >= 5).sum())}


def test_no_save_output_prints_summary(fast_de, monkeypatch, capsys):
    monkeypatch.setattr(mp, "load_classified_mtbs", lambda *a, **k: fake_classified())
    monkeypatch.setattr(mp.ns, "FAMILIES", ("exponential",))
    cli.main(["fit-mtbs-dataset", "--grouping", "lifeform", "--min_fire_count", "100",
              "--r_boot", "2", "--no-save_output"])
    out = capsys.readouterr().out
    assert "Best stationary fit" in out
    assert not (wcfg.load_paths().output / "fits").exists()
