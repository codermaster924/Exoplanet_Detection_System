"""
detection.py
-------------
Stage 3 of the pipeline: search the detrended light curve for periodic dips
using the Transit Least Squares (TLS) algorithm, which matches a physically
accurate limb-darkened transit template rather than BLS's crude box model.

A detection becomes a Threshold Crossing Event (TCE) once it clears the
SDE or MES significance threshold from config.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np


# ---------------------------------------------------------------------------
# Single-transit detection
# ---------------------------------------------------------------------------

@dataclass
class SingleTransitResult:
    """A candidate isolated transit event found by a matched-filter sweep."""

    found: bool                   # True if at least one candidate clears thresholds
    best_snr: float               # SNR of the strongest candidate
    best_depth_ppm: float         # depth in ppm of the strongest candidate
    best_duration_hrs: float      # duration in hours of the strongest candidate
    best_t0: float                # mid-transit time [days] of the strongest candidate
    confidence_score: float       # 0–100 weighted score (see _compute_st_confidence)
    tier: str                     # "STRONG" / "CANDIDATE" / "WEAK" / "REJECTED"
    recommendation: str           # human-readable recommendation string
    all_candidates: List[dict] = field(default_factory=list)  # every dip that passed hard cuts


def _compute_st_confidence(snr: float, depth_ppm: float, duration_hrs: float,
                            symmetry: float, baseline_score: float,
                            shape_score: float) -> float:
    """
    Compute a 0–100 weighted confidence score following the literature weights:
      35% SNR | 20% shape | 15% symmetry | 15% baseline | 10% depth | 5% duration
    """
    # --- SNR score (0→0 at snr=6, 100 at snr>=12) -----------------------
    snr_score = float(np.clip((snr - 6.0) / (12.0 - 6.0), 0.0, 1.0))

    # --- Depth score (peak 200–5000 ppm, penalty outside, hard-zero >15000) ---
    if depth_ppm < 200 or depth_ppm > 15_000:
        depth_score = 0.0
    elif depth_ppm <= 5_000:
        depth_score = float(np.interp(depth_ppm, [200, 500, 5000], [0.6, 1.0, 1.0]))
    else:
        depth_score = float(np.interp(depth_ppm, [5000, 15000], [1.0, 0.3]))

    # --- Duration score (3–12 hr preferred) -------------------------------
    if duration_hrs < 1.0 or duration_hrs > 24.0:
        dur_score = 0.0
    elif 3.0 <= duration_hrs <= 12.0:
        dur_score = 1.0
    elif duration_hrs < 3.0:
        dur_score = float(np.interp(duration_hrs, [1.0, 3.0], [0.2, 1.0]))
    else:
        dur_score = float(np.interp(duration_hrs, [12.0, 24.0], [1.0, 0.2]))

    total = (
        0.35 * snr_score
        + 0.20 * float(np.clip(shape_score, 0.0, 1.0))
        + 0.15 * float(np.clip(symmetry, 0.0, 1.0))
        + 0.15 * float(np.clip(baseline_score, 0.0, 1.0))
        + 0.10 * depth_score
        + 0.05 * dur_score
    ) * 100.0
    return float(np.clip(total, 0.0, 100.0))


def _single_transit_tier(confidence: float, snr: float) -> tuple[str, str]:
    """Return (tier, recommendation) from confidence score and SNR."""
    if confidence >= 80 and snr >= 10:
        tier = "STRONG"
        rec = (
            f"STRONG single-transit candidate (confidence={confidence:.0f}/100, SNR={snr:.1f}). "
            "Recommend scheduling a follow-up observation to catch a second transit and confirm "
            "the period. Priority: HIGH."
        )
    elif confidence >= 60:
        tier = "CANDIDATE"
        rec = (
            f"Single-transit candidate (confidence={confidence:.0f}/100, SNR={snr:.1f}). "
            "Signal passes quality cuts but is not yet compelling on its own. "
            "Recommend checking neighbouring pixels for contamination and "
            "obtaining a second epoch if observing time allows."
        )
    elif confidence >= 40:
        tier = "WEAK"
        rec = (
            f"Weak single-transit hint (confidence={confidence:.0f}/100, SNR={snr:.1f}). "
            "Likely noise or stellar variability. Manual inspection advised before "
            "committing any follow-up resources."
        )
    else:
        tier = "REJECTED"
        rec = (
            f"Event rejected by single-transit scorer (confidence={confidence:.0f}/100, "
            f"SNR={snr:.1f}). Does not meet minimum quality thresholds."
        )
    return tier, rec


def run_single_transit_search(
    time: np.ndarray,
    flux: np.ndarray,
    snr_threshold: float = 8.0,
    min_depth_ppm: float = 200.0,
    max_depth_ppm: float = 15_000.0,
    duration_grid_hrs: tuple = (3.0, 5.0, 7.0, 9.0, 12.0),
    cadence_days: Optional[float] = None,
) -> SingleTransitResult:
    """
    Scan a detrended light curve for isolated single-transit dips using a
    matched-filter bank of box templates at several durations.

    Parameters
    ----------
    time, flux : np.ndarray
        Detrended light curve (flux ~1.0 baseline).
    snr_threshold : float
        Hard minimum SNR to keep a candidate.
    min_depth_ppm, max_depth_ppm : float
        Hard depth range in ppm.
    duration_grid_hrs : tuple
        Box durations to sweep in hours.
    cadence_days : float, optional
        Typical cadence; estimated from the time array if not given.

    Returns
    -------
    SingleTransitResult
    """
    if cadence_days is None:
        diffs = np.diff(time)
        cadence_days = float(np.nanmedian(diffs[diffs < 0.05]))

    # Robust local noise via MAD across the full curve
    global_mad = float(np.nanmedian(np.abs(flux - np.nanmedian(flux)))) * 1.4826
    if global_mad == 0:
        global_mad = float(np.nanstd(flux)) or 1e-6

    candidates = []

    for dur_hrs in duration_grid_hrs:
        dur_days = dur_hrs / 24.0
        half_w = max(1, int(round(dur_days / cadence_days / 2)))
        window_pts = 2 * half_w + 1

        n = len(flux)
        for i in range(half_w, n - half_w):
            in_idx = slice(i - half_w, i + half_w + 1)
            # local noise from flanking windows
            flank_left = flux[max(0, i - 3 * half_w): i - half_w]
            flank_right = flux[i + half_w + 1: min(n, i + 3 * half_w + 1)]
            flanks = np.concatenate([flank_left, flank_right])
            if len(flanks) < 4:
                continue
            local_baseline = float(np.nanmedian(flanks))
            local_mad = float(np.nanmedian(np.abs(flanks - local_baseline))) * 1.4826
            if local_mad == 0:
                local_mad = global_mad

            in_flux = flux[in_idx]
            depth = local_baseline - float(np.nanmean(in_flux))   # positive = dip
            if depth <= 0:
                continue
            depth_ppm = depth * 1e6
            snr = depth / (local_mad / np.sqrt(window_pts))

            # --- Hard cuts ---
            if snr < snr_threshold:
                continue
            if depth_ppm < min_depth_ppm or depth_ppm > max_depth_ppm:
                continue

            # --- Symmetry: compare left vs right half mean ---
            left_half = flux[i - half_w: i]
            right_half = flux[i + 1: i + half_w + 1]
            if len(left_half) > 0 and len(right_half) > 0:
                sym_diff = abs(float(np.nanmean(left_half)) - float(np.nanmean(right_half)))
                symmetry = float(np.clip(1.0 - sym_diff / (local_mad + 1e-10), 0.0, 1.0))
            else:
                symmetry = 0.5

            # --- Baseline stability: std of flanks relative to noise ---
            baseline_std = float(np.nanstd(flanks))
            baseline_score = float(np.clip(1.0 - baseline_std / (3 * local_mad + 1e-10), 0.0, 1.0))

            # --- Shape: trapezoid-ish vs spike (compare in-transit std) ---
            in_std = float(np.nanstd(in_flux))
            shape_score = float(np.clip(1.0 - in_std / (depth + 1e-10), 0.0, 1.0))

            confidence = _compute_st_confidence(
                snr, depth_ppm, dur_hrs, symmetry, baseline_score, shape_score
            )
            if confidence < 40:
                continue

            candidates.append({
                "t0": float(time[i]),
                "duration_hrs": dur_hrs,
                "depth_ppm": depth_ppm,
                "snr": snr,
                "symmetry": symmetry,
                "baseline_score": baseline_score,
                "shape_score": shape_score,
                "confidence": confidence,
            })

    if not candidates:
        return SingleTransitResult(
            found=False, best_snr=0.0, best_depth_ppm=0.0,
            best_duration_hrs=0.0, best_t0=float(np.nanmedian(time)),
            confidence_score=0.0, tier="REJECTED",
            recommendation=(
                "No single-transit candidate found above quality thresholds "
                f"(SNR≥{snr_threshold}, depth {min_depth_ppm:.0f}–{max_depth_ppm:.0f} ppm). "
                "The light curve shows no clear isolated transit-like dip."
            ),
            all_candidates=[],
        )

    # De-duplicate: keep highest-confidence event per duration-cluster
    # (two templates on the same dip give similar t0; keep the best)
    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    deduplicated = []
    for c in candidates:
        too_close = any(abs(c["t0"] - prev["t0"]) < c["duration_hrs"] / 24.0 for prev in deduplicated)
        if not too_close:
            deduplicated.append(c)

    best = deduplicated[0]
    tier, rec = _single_transit_tier(best["confidence"], best["snr"])

    return SingleTransitResult(
        found=True,
        best_snr=best["snr"],
        best_depth_ppm=best["depth_ppm"],
        best_duration_hrs=best["duration_hrs"],
        best_t0=best["t0"],
        confidence_score=best["confidence"],
        tier=tier,
        recommendation=rec,
        all_candidates=deduplicated,
    )


@dataclass
class TCEResult:
    """Threshold Crossing Event: a TLS detection that cleared the significance bar."""

    period: float
    t0: float
    duration: float          # days
    depth: float              # fractional (1 - relative flux at minimum)
    sde: float
    mes: float
    is_tce: bool
    odd_even_mismatch: float  # TLS's own odd/even depth-difference statistic, in sigma
    transit_count: int
    snr: float
    raw_results: object       # full transitleastsquares results object, for plotting


def run_tls_search(
    time: np.ndarray,
    flux: np.ndarray,
    period_min_days: float = 0.5,
    period_max_days: float = 20.0,
    sde_threshold: float = 7.0,
    mes_threshold: float = 7.1,
    oversampling_factor: int = 3,
    duration_grid_step: float = 1.05,
    stellar_radius_rsun: Optional[float] = None,
    stellar_mass_msun: Optional[float] = None,
) -> TCEResult:
    """
    Run a TLS period search on a detrended light curve and package the
    result. The light curve passed in should already be flattened (see
    detrending.py): TLS searches for dips relative to a flat baseline of 1.0.

    Returns
    -------
    TCEResult
        is_tce is True only if SDE > sde_threshold OR MES > mes_threshold,
        matching the spec's "SDE > 7.0 or MES > 7.1" rule for forwarding a
        signal to the classification stage.
    """
    from transitleastsquares import transitleastsquares

    model = transitleastsquares(time, flux)
    kwargs = dict(
        period_min=period_min_days,
        period_max=period_max_days,
        oversampling_factor=oversampling_factor,
        duration_grid_step=duration_grid_step,
        show_progress_bar=False,
    )
    if stellar_radius_rsun is not None:
        kwargs["R_star"] = stellar_radius_rsun
    if stellar_mass_msun is not None:
        kwargs["M_star"] = stellar_mass_msun

    results = model.power(**kwargs)

    # MES (Multiple Event Statistic): depth normalized by the mean in-transit
    # flux uncertainty, computed directly rather than relying on a specific
    # TLS attribute name (these vary slightly across transitleastsquares
    # versions).
    depth = float(1.0 - results.depth) if hasattr(results, "depth") else float(1.0 - np.min(results.model_lightcurve_model))
    in_transit_mask = np.asarray(results.transit_depths) if hasattr(results, "transit_depths") else None
    if in_transit_mask is not None and len(in_transit_mask) > 0:
        depth_unc = np.nanstd(in_transit_mask)
        mes = depth / depth_unc if depth_unc > 0 else 0.0
    else:
        mes = float(getattr(results, "snr", 0.0))

    sde = float(results.SDE)
    odd_even = float(getattr(results, "odd_even_mismatch", 0.0))
    transit_count = int(getattr(results, "transit_count", 0))
    snr = float(getattr(results, "snr", 0.0))

    is_tce = (sde > sde_threshold) or (mes > mes_threshold)

    return TCEResult(
        period=float(results.period),
        t0=float(results.T0),
        duration=float(results.duration),
        depth=depth,
        sde=sde,
        mes=mes,
        is_tce=is_tce,
        odd_even_mismatch=odd_even,
        transit_count=transit_count,
        snr=snr,
        raw_results=results,
    )
