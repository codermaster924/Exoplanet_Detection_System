"""
feature_extraction.py
----------------------
Stage 4 of the pipeline.

The original spec calls for a multi-branch CNN with five input branches
(global view, local view, odd/even view, centroid motion, stellar
parameters). Since this project uses a Random Forest instead of a CNN,
each branch is translated into a handful of physically meaningful SCALAR
features rather than a raw binned array -- this is the standard way to feed
"multi-view" transit diagnostics into a tree-based model (the same idea
behind the Kepler Robovetter / Autovetter features), and it has a real
practical advantage here: scalar diagnostic features generalize across
Kepler and TESS much better than raw flux arrays do, since the two missions
have different cadences, baselines and noise properties (see the dataset
discussion in the README).

Each function below corresponds 1:1 to a branch in the spec's table:
    global view        -> global_view_features()
    local view          -> local_view_features()   (this is where the
                            U-shape vs V-shape morphology score lives)
    odd/even view        -> odd_even_features()
    centroid motion       -> centroid_features()
    stellar parameters    -> stellar_features()

`extract_features(...)` runs all five and flattens them into one dict that
is ready to hand to the Random Forest (see classification.py).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats


FEATURE_NAMES = [
    # detection-stage features
    "sde", "mes", "snr", "period_days", "duration_hours", "depth_ppm", "transit_count",
    # global view
    "global_oot_scatter_ppm", "secondary_eclipse_depth_ppm", "secondary_eclipse_sigma",
    "global_skewness",
    # local view (shape / morphology)
    "flat_bottom_fraction", "ingress_egress_asymmetry", "v_shape_score",
    # odd/even view
    "odd_even_depth_diff_sigma", "odd_depth_ppm", "even_depth_ppm",
    # centroid motion
    "centroid_shift_significance", "centroid_in_out_amplitude",
    # stellar parameters + physical consistency
    "stellar_teff", "stellar_logg", "stellar_radius_rsun",
    "implied_companion_radius_rjup", "depth_too_large_for_planet",
    # mission flag (helps the model learn mission-specific quirks if present in training data)
    "is_tess",
]


def phase_fold(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Fold time onto [-0.5, 0.5) in units of orbital phase."""
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    return phase


def _bin_phase_curve(phase: np.ndarray, flux: np.ndarray, lo: float, hi: float, n_bins: int):
    """
    Bin a phase-folded curve into n_bins equal-width bins over [lo, hi).
    Averaging within each bin is what makes shape statistics (flat-bottom
    fraction, asymmetry, etc.) robust to point-to-point photometric noise --
    using raw per-cadence points directly is dominated by noise rather than
    the underlying transit geometry, especially for shallow/noisy signals.

    Returns (bin_centers, bin_means), both length n_bins, with np.nan in
    any bin that had no points landing in it.
    """
    edges = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    means = np.full(n_bins, np.nan)
    for i in range(n_bins):
        sel = flux[bin_idx == i]
        if sel.size > 0:
            means[i] = np.nanmean(sel)
    return centers, means


# -----------------------------------------------------------------------------
# Global view: detects secondary eclipses / sinusoidal out-of-transit variation
# -----------------------------------------------------------------------------
def global_view_features(phase: np.ndarray, flux: np.ndarray, duration_phase: float, n_bins: int = 201) -> dict:
    centers, means = _bin_phase_curve(phase, flux, -0.5, 0.5, n_bins)
    valid = np.isfinite(means)

    in_transit = np.abs(centers) < duration_phase * 0.5
    near_secondary = np.abs(np.abs(centers) - 0.5) < duration_phase * 0.5
    out_of_transit = valid & ~in_transit & ~near_secondary

    oot_bins = means[out_of_transit]
    oot_scatter = float(np.nanstd(oot_bins)) if oot_bins.size > 5 else float(np.nanstd(flux))

    if np.any(valid & near_secondary) and oot_bins.size > 5:
        secondary_depth = float(1.0 - np.nanmedian(means[valid & near_secondary]))
        secondary_sigma = secondary_depth / (oot_scatter / max(np.sqrt((valid & near_secondary).sum()), 1.0))
    else:
        secondary_depth, secondary_sigma = 0.0, 0.0

    skewness = float(stats.skew(means[valid])) if valid.sum() > 10 else 0.0

    return {
        "global_oot_scatter_ppm": oot_scatter * 1e6,
        "secondary_eclipse_depth_ppm": max(secondary_depth, 0.0) * 1e6,
        "secondary_eclipse_sigma": max(secondary_sigma, 0.0),
        "global_skewness": skewness,
    }


# -----------------------------------------------------------------------------
# Local view: U-shape (planet) vs V-shape (grazing/EB) morphology
# -----------------------------------------------------------------------------
def local_view_features(
    phase: np.ndarray, flux: np.ndarray, duration_phase: float,
    half_width_in_durations: float = 2.0, n_bins: int = 61,
) -> dict:
    window = duration_phase * half_width_in_durations
    local_mask = np.abs(phase) < window
    if local_mask.sum() < 8:
        return {"flat_bottom_fraction": 0.0, "ingress_egress_asymmetry": 0.0, "v_shape_score": 0.5}

    centers, means = _bin_phase_curve(phase[local_mask], flux[local_mask], -window, window, n_bins)
    valid = np.isfinite(means)
    if valid.sum() < 5:
        return {"flat_bottom_fraction": 0.0, "ingress_egress_asymmetry": 0.0, "v_shape_score": 0.5}

    out_of_transit_bins = valid & (np.abs(centers) > duration_phase)
    baseline = np.nanmedian(means[out_of_transit_bins]) if out_of_transit_bins.sum() >= 2 else np.nanmedian(means[valid])

    depth_series = baseline - means  # positive = dimming, one value per bin
    in_transit_bins = valid & (np.abs(centers) < duration_phase * 0.5)

    max_depth = np.nanmax(depth_series[in_transit_bins]) if in_transit_bins.sum() else 0.0
    if max_depth <= 0 or in_transit_bins.sum() < 3:
        flat_bottom_fraction, v_shape_score, asymmetry = 0.0, 0.5, 0.0
    else:
        # Flat-bottom fraction: what fraction of *binned* in-transit points
        # sit within 30% of the maximum (binned) depth? A flat-bottomed
        # (U-shaped, planet-like) transit spends a large fraction of its
        # duration near full depth. A pointy, V-shaped eclipse spends almost
        # no time there -- depth rises and falls continuously.
        near_bottom = depth_series[in_transit_bins] > 0.7 * max_depth
        flat_bottom_fraction = float(near_bottom.sum() / in_transit_bins.sum())
        v_shape_score = float(1.0 - flat_bottom_fraction)  # 0 = clean U, 1 = sharp V

        # Ingress/egress symmetry: compare average depth on the rising vs
        # falling half of the local window.
        in_transit_centers = centers[in_transit_bins]
        in_transit_depth = depth_series[in_transit_bins]
        left = in_transit_depth[in_transit_centers < 0]
        right = in_transit_depth[in_transit_centers >= 0]
        if left.size > 1 and right.size > 1:
            asymmetry = float(abs(np.mean(left) - np.mean(right)) / max_depth)
        else:
            asymmetry = 0.0

    return {
        "flat_bottom_fraction": flat_bottom_fraction,
        "ingress_egress_asymmetry": asymmetry,
        "v_shape_score": v_shape_score,
    }


# -----------------------------------------------------------------------------
# Odd/even view: catches EBs masquerading as planets at half their true period
# -----------------------------------------------------------------------------
def odd_even_features(
    time: np.ndarray, flux: np.ndarray, period: float, t0: float, duration_days: float
) -> dict:
    epoch_number = np.round((time - t0) / period)
    is_odd = (epoch_number % 2 == 1)
    phase = phase_fold(time, period, t0)
    in_transit = np.abs(phase) < (duration_days / period) * 0.5

    odd_flux = flux[in_transit & is_odd]
    even_flux = flux[in_transit & ~is_odd]

    if odd_flux.size < 3 or even_flux.size < 3:
        return {"odd_even_depth_diff_sigma": 0.0, "odd_depth_ppm": 0.0, "even_depth_ppm": 0.0}

    baseline = np.nanmedian(flux[~in_transit]) if np.any(~in_transit) else 1.0
    odd_depth = float(baseline - np.nanmedian(odd_flux))
    even_depth = float(baseline - np.nanmedian(even_flux))
    odd_err = np.nanstd(odd_flux) / max(np.sqrt(odd_flux.size), 1.0)
    even_err = np.nanstd(even_flux) / max(np.sqrt(even_flux.size), 1.0)
    combined_err = np.sqrt(odd_err ** 2 + even_err ** 2)

    diff_sigma = abs(odd_depth - even_depth) / combined_err if combined_err > 0 else 0.0

    return {
        "odd_even_depth_diff_sigma": float(diff_sigma),
        "odd_depth_ppm": odd_depth * 1e6,
        "even_depth_ppm": even_depth * 1e6,
    }


# -----------------------------------------------------------------------------
# Centroid motion: flags background eclipsing binary blends
# -----------------------------------------------------------------------------
def centroid_features(
    time: np.ndarray,
    centroid_col: Optional[np.ndarray],
    centroid_row: Optional[np.ndarray],
    period: float,
    t0: float,
    duration_days: float,
) -> dict:
    if centroid_col is None or centroid_row is None:
        return {"centroid_shift_significance": 0.0, "centroid_in_out_amplitude": 0.0}

    phase = phase_fold(time, period, t0)
    in_transit = np.abs(phase) < (duration_days / period) * 0.5
    if in_transit.sum() < 3 or (~in_transit).sum() < 3:
        return {"centroid_shift_significance": 0.0, "centroid_in_out_amplitude": 0.0}

    centroid_mag = np.sqrt(np.asarray(centroid_col) ** 2 + np.asarray(centroid_row) ** 2)
    in_mean = np.nanmean(centroid_mag[in_transit])
    out_mean = np.nanmean(centroid_mag[~in_transit])
    out_std = np.nanstd(centroid_mag[~in_transit])

    amplitude = float(in_mean - out_mean)
    significance = float(amplitude / out_std) if out_std > 0 else 0.0

    return {
        "centroid_shift_significance": significance,
        "centroid_in_out_amplitude": amplitude,
    }


# -----------------------------------------------------------------------------
# Stellar parameters: physical-plausibility check on the transit depth
# -----------------------------------------------------------------------------
def stellar_features(depth: float, stellar_params: Optional[dict], mission: str) -> dict:
    stellar_params = stellar_params or {}
    teff = float(stellar_params.get("teff") or 5700.0)
    logg = float(stellar_params.get("logg") or 4.4)
    radius_rsun = float(stellar_params.get("radius") or 1.0)

    rp_over_rs = np.sqrt(max(depth, 0.0))
    rsun_to_rjup = 9.731  # R_sun / R_jup
    implied_rp_rjup = rp_over_rs * radius_rsun * rsun_to_rjup

    # A companion bigger than ~2 R_jup cannot be a planet under standard
    # formation models -- it's a brown dwarf or a stellar companion. This is
    # the "depth consistent with stellar radius" physical check from the spec.
    too_large_for_planet = float(implied_rp_rjup > 2.0)

    return {
        "stellar_teff": teff,
        "stellar_logg": logg,
        "stellar_radius_rsun": radius_rsun,
        "implied_companion_radius_rjup": float(implied_rp_rjup),
        "depth_too_large_for_planet": too_large_for_planet,
        "is_tess": float(mission.upper() == "TESS" or mission.upper() == "SYNTHETIC"),
    }


# -----------------------------------------------------------------------------
# Master extraction function
# -----------------------------------------------------------------------------
def extract_features(
    time: np.ndarray,
    flux: np.ndarray,
    tce,  # detection.TCEResult
    centroid_col: Optional[np.ndarray] = None,
    centroid_row: Optional[np.ndarray] = None,
    stellar_params: Optional[dict] = None,
    mission: str = "TESS",
    global_view_bins: int = 201,
    local_view_bins: int = 61,
    local_view_half_width_in_durations: float = 2.0,
) -> dict:
    """Run all five feature branches and return one flat dict for the RF."""
    period, t0, duration_days = tce.period, tce.t0, tce.duration
    duration_phase = duration_days / period

    phase = phase_fold(time, period, t0)

    features = {
        "sde": tce.sde,
        "mes": tce.mes,
        "snr": tce.snr,
        "period_days": period,
        "duration_hours": duration_days * 24.0,
        "depth_ppm": tce.depth * 1e6,
        "transit_count": tce.transit_count,
    }
    features.update(global_view_features(phase, flux, duration_phase, n_bins=global_view_bins))
    features.update(local_view_features(phase, flux, duration_phase, local_view_half_width_in_durations, n_bins=local_view_bins))
    features.update(odd_even_features(time, flux, period, t0, duration_days))
    features.update(centroid_features(time, centroid_col, centroid_row, period, t0, duration_days))
    features.update(stellar_features(tce.depth, stellar_params, mission))

    # Ensure every declared feature name is present (defensive default = 0.0)
    for name in FEATURE_NAMES:
        features.setdefault(name, 0.0)

    return features
