"""
detrending.py
--------------
Stage 2 of the pipeline: remove low-frequency stellar variability (pulsations,
starspot rotation) while preserving the shape of any real transit.

Per the spec, this uses `wotan`'s time-windowed sliding estimator based on
Tukey's biweight robust M-estimator. The biweight function down-weights
outliers -- including the in-transit dip itself -- while computing the
local baseline, so the transit's ingress, egress and depth survive the
flattening step instead of being absorbed into the trend.

The sliding window length is set to ~3x the maximum expected transit
duration, per the spec, so the window is wide enough that the transit
never spans more than a third of it (avoiding the trend "eating" the dip).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def detrend_light_curve(
    time: np.ndarray,
    flux: np.ndarray,
    expected_transit_duration_days: float,
    method: str = "biweight",
    window_multiple: float = 3.0,
    break_tolerance_days: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten a light curve with wotan, preserving transit shape.

    Parameters
    ----------
    time, flux : np.ndarray
        Input light curve (flux should already be normalized to ~1.0).
    expected_transit_duration_days : float
        Rough guess at the maximum transit duration you care about. If you
        don't know it yet, a safe default is ~0.1-0.2 days for short-period
        planets; widen it for longer periods. The window is scaled off this.
    method : str
        wotan detrending method. "biweight" implements Tukey's biweight.
        Other wotan methods ("savgol", "spline", "lowess", ...) work too if
        you want to compare, but the spec calls for biweight specifically
        because of its robustness to the transit acting as an "outlier".
    window_multiple : float
        Window length = window_multiple * expected_transit_duration_days.
    break_tolerance_days : float
        Gaps in time longer than this are treated as separate segments so
        the trend isn't smeared across data gaps (e.g. TESS downlink gaps).

    Returns
    -------
    flatten_flux : np.ndarray
        Detrended flux, still centered near 1.0, transit depths preserved.
    trend_flux : np.ndarray
        The fitted baseline trend that was divided out (useful for the
        diagnostic plot showing the spline overlaid on the raw light curve).
    """
    from wotan import flatten

    window_length = max(window_multiple * expected_transit_duration_days, 0.05)

    flatten_flux, trend_flux = flatten(
        time,
        flux,
        method=method,
        window_length=window_length,
        break_tolerance=break_tolerance_days,
        return_trend=True,
        cval=5.0,  # standard tuning constant for Tukey's biweight
    )
    return flatten_flux, trend_flux


def estimate_duration_grid_seed(period_days: float, stellar_radius_rsun: float = 1.0) -> float:
    """
    Quick order-of-magnitude transit duration estimate (Kepler's third law +
    a central transit assumption) used only to seed the detrending window
    before a real period/duration is known from TLS. Not a substitute for
    the duration TLS itself reports.
    """
    # T_dur ~ (P / pi) * (R_star / a), with a/R_star ~ (P/365)^(2/3) * 215 for a Sun-like star
    a_over_rstar = max(3.0, 215.0 * (period_days / 365.25) ** (2.0 / 3.0) / stellar_radius_rsun)
    duration_days = (period_days / np.pi) * (1.0 / a_over_rstar)
    return float(np.clip(duration_days, 0.02, 1.0))
