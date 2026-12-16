"""Kuiper two-sample statistic, used to choose the min_fire cutoff (notebook 1)."""

import warnings

import numpy as np


def kuiper_statistic(data1, data2):
    """Compute the Kuiper statistic between two one-dimensional samples.

    The Kuiper statistic is similar to the Kolmogorov–Smirnov statistic but
    is equally sensitive at the tails and the center of the distributions.

    Args:
        data1 (np.ndarray): First dataset (1D array-like).
        data2 (np.ndarray): Second dataset (1D array-like).

    Returns:
        float: Kuiper statistic value measuring distributional difference.
    """
    # Sort both datasets
    data1 = np.sort(data1)
    data2 = np.sort(data2)

    # Compute empirical CDFs across combined range
    n1, n2 = len(data1), len(data2)
    all_data = np.concatenate([data1, data2])
    cdf1 = np.searchsorted(data1, all_data, side="right") / n1
    cdf2 = np.searchsorted(data2, all_data, side="right") / n2

    # Compute maximum positive and negative differences
    d_plus = np.max(cdf1 - cdf2)
    d_minus = np.max(cdf2 - cdf1)

    # Kuiper statistic is the sum of both
    return d_plus + d_minus


def kuiper_for_alpha(mtbs_df, idaho_df, alpha, area_col="area_km2"):
    """Compute the Kuiper statistic after filtering datasets by a minimum fire size.

    Args:
        mtbs_df (DataFrame): MTBS dataset containing fire size column.
        idaho_df (DataFrame): Idaho dataset containing fire size column.
        alpha (float): Fire size threshold (km²) used to filter both datasets.
        area_col (str, optional): Name of the fire size column. Defaults to "area_km2".

    Returns:
        float: Kuiper statistic computed for the filtered datasets.
    """
    # Filter both datasets for fires larger than alpha
    mtbs_filt = mtbs_df[mtbs_df[area_col] > alpha]
    idaho_filt = idaho_df[idaho_df[area_col] > alpha]

    # Compute and return the Kuiper statistic
    return kuiper_statistic(mtbs_filt[area_col].values, idaho_filt[area_col].values)


def kuiper_scan(df1, df2, alphas, area_col="area_km2", print_top_vals=True,
                n_top=10, rtol=0.05):
    """Kuiper statistic at each threshold in ``alphas``.

    Args:
        df1, df2 (DataFrame): Datasets containing the fire size column.
        alphas (array-like): Fire size thresholds (km²) to scan, assumed sorted.
        area_col (str, optional): Name of the fire size column.
        print_top_vals (bool, optional): If True, print the ``n_top`` alphas
            with the lowest Kuiper statistics. Defaults to True.
        n_top (int, optional): Number of alphas to print. Defaults to 10.
        rtol (float, optional): Relative tolerance for flagging competing
            minima. Alphas with ``kuiper <= min_kuiper * (1 + rtol)`` count as
            near-minimal; if they form more than one contiguous run in
            ``alphas`` (i.e. separate basins), a warning is raised.
            Defaults to 0.05.

    Returns:
        (kuipers, min_alpha, min_kuiper)
    """
    alphas = np.asarray(alphas)
    kuipers = np.array([kuiper_for_alpha(df1, df2, a, area_col) for a in alphas])
    min_idx = np.argmin(kuipers)
    min_kuiper = kuipers[min_idx]

    if print_top_vals:
        order = np.argsort(kuipers, kind="stable")[:n_top]
        print(f"Top {len(order)} alphas by lowest Kuiper statistic:")
        print(f"  {'rank':>4}  {'alpha':>12}  {'kuiper':>10}")
        for rank, i in enumerate(order, start=1):
            print(f"  {rank:>4}  {alphas[i]:>12.4g}  {kuipers[i]:>10.5f}")

    # Check for multiple separated near-minimal regions (competing minima)
    near_idx = np.flatnonzero(kuipers <= min_kuiper * (1 + rtol))
    runs = np.split(near_idx, np.flatnonzero(np.diff(near_idx) > 1) + 1)
    if len(runs) > 1:
        basins = ", ".join(
            f"alpha~{alphas[r[np.argmin(kuipers[r])]]:.4g} "
            f"(K={kuipers[r].min():.5f})"
            for r in runs
        )
        warnings.warn(
            f"kuiper_scan found {len(runs)} separate regions of alpha with "
            f"Kuiper statistic within {rtol:.0%} of the minimum "
            f"({min_kuiper:.5f}); the minimum may not be unique. "
            f"Candidate minima: {basins}",
            stacklevel=2,
        )

    return kuipers, alphas[min_idx], min_kuiper
