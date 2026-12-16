"""Command-line entry points for wildfire_stats.

Usage::

    python -m wildfire_stats.main fit-mtbs-dataset --classification EVT --grouping lifeform
    fit-mtbs-dataset --classification EVT --grouping lifeform     # console script (pip install -e .)

``fit-mtbs-dataset`` classifies every MTBS fire with LANDFIRE EVT or static MODIS,
groups the fires, and fits stationary and nonstationary versions of every
distribution in each group with enough fires. See
``wildfire_stats.fitting.mtbs_pipeline`` and ``docs/nonstationary_fitting_methods.md``.
"""

from __future__ import annotations

import argparse
import sys

from wildfire_stats import config as cfg
from wildfire_stats.fitting.mtbs_pipeline import GROUPINGS  # light import: no geopandas / powerlaw


def _add_fit_mtbs_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--classification", type=str.upper, choices=list(GROUPINGS), default="EVT",
        help="Land-cover dataset used to classify the fires (default: EVT).",
    )
    p.add_argument(
        "--grouping", default=None,
        help="EVT: physiognomy (EVT_PHYS), vegname (EVT_NAME) or lifeform (EVT_LF); "
             "MODIS: igbp (static IGBP class). Default: the first option for the classification.",
    )
    p.add_argument(
        "--min_fire_size", type=float, default=None,
        help="Minimum fire size in km^2, also the xmin of every fit "
             f"(default: min_fire in default_assumptions.yaml, currently {cfg.get('min_fire')}).",
    )
    p.add_argument(
        "--min_fire_count", type=int, default=100,
        help="Fit a group only if it has at least this many fires >= min_fire_size (default: 100).",
    )
    p.add_argument(
        "--save_output", action=argparse.BooleanOptionalAction, default=True,
        help="Write the results table (.csv), run metadata (.json) and raw fits (.pkl) to "
             "data/output/fits (default: on). With --no-save_output a summary is printed instead.",
    )
    p.add_argument(
        "--r_boot", type=int, default=None,
        help="Bootstrap replicates for both static and nonstationary fits (>= 2; default: "
             "static_R_boot / timevary_R_boot from the yaml). Use a small value for a quick test.",
    )
    p.add_argument(
        "--n_jobs", type=int, default=1,
        help="Number of groups fit in parallel (processes; default: 1).",
    )
    p.add_argument(
        "--reclassify", action="store_true",
        help="Rebuild the cached fire classification from the rasters (slow).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wildfire-stats", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser(
        "fit-mtbs-dataset",
        help="Classify MTBS fires, group them, and fit stationary + nonstationary distributions.",
        description="Classify MTBS fires with EVT or MODIS, group them, and fit stationary and "
                    "nonstationary versions of every distribution in each group.",
    )
    _add_fit_mtbs_args(fit)
    return parser


def _validate_fit_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    options = tuple(GROUPINGS[args.classification])
    if args.grouping is None:
        args.grouping = options[0]
    args.grouping = args.grouping.lower()
    if args.grouping not in options:
        parser.error(f"--grouping for {args.classification} must be one of {', '.join(options)} "
                     f"(got {args.grouping!r})")
    if args.min_fire_size is not None and args.min_fire_size <= 0:
        parser.error("--min_fire_size must be positive")
    if args.min_fire_count < 1:
        parser.error("--min_fire_count must be at least 1")
    if args.r_boot is not None and args.r_boot < 2:
        parser.error("--r_boot must be at least 2")
    if args.n_jobs < 1:
        parser.error("--n_jobs must be at least 1")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "fit-mtbs-dataset":
        _validate_fit_args(parser, args)
        from wildfire_stats.fitting import mtbs_pipeline

        sys.stderr = sys.__stderr__  # in case anything imported the powerlaw fork already
        mtbs_pipeline.run_fit_mtbs_dataset(
            classification=args.classification,
            grouping=args.grouping,
            min_fire_size=args.min_fire_size,
            min_fire_count=args.min_fire_count,
            save_output=args.save_output,
            r_boot=args.r_boot,
            n_jobs=args.n_jobs,
            reclassify=args.reclassify,
        )
    return 0


def fit_mtbs_dataset_entry(argv=None) -> int:
    """Console script ``fit-mtbs-dataset [args]`` (same as ``wildfire-stats fit-mtbs-dataset``)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    return main(["fit-mtbs-dataset", *argv])


if __name__ == "__main__":
    sys.exit(main())
