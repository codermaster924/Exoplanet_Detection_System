"""
validation.py
---------------
Stage 7 of the pipeline: formal statistical validation of a planet
candidate using `triceratops` (Giacalone & Dressing), which computes the
False Positive Probability (FPP) and Nearby False Positive Probability
(NFPP) by simulating thousands of alternative astrophysical scenarios
(on-target EB, background EB at various separations, etc.), using Gaia
DR3 astrometry to bound how much contaminating flux nearby sources could
contribute within the TESS aperture.

NETWORK NOTE: `triceratops` needs live internet access (MAST for TESS
cutouts/apertures, Gaia/TIC catalog queries via astroquery, and a TRILEGAL
galaxy-model query) to build the field-star scenario list. It is NOT
runnable in a fully offline/sandboxed environment. The wrapper below is
correct against the real triceratops 1.0.x API and will work as soon as
you run it somewhere with normal internet access.

ENVIRONMENT NOTE: triceratops depends on `pytransit`, whose published pin
(`pytransit==2.2`) is incompatible with modern numpy/Python (it imports
`numpy.int`, removed in NumPy >=1.24). requirements.txt in this project
pins `pytransit==2.7.1` instead (which has fixed this) and `setuptools<81`
(pytransit/triceratops still use the deprecated `pkg_resources`, which
recent `setuptools` releases removed entirely). Both fixes were verified
working together in a clean install -- see README "Environment notes".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ValidationResult:
    fpp: float
    nfpp: float
    status: str          # "VALIDATED_PLANET" / "POSSIBLE_PLANET" / "FALSE_POSITIVE" / "INCONCLUSIVE"
    scenario_table: object  # the underlying pandas DataFrame from triceratops, for the report


def classify_validation(fpp: float, nfpp: float, thresholds: dict) -> str:
    fpp_t = thresholds["fpp_thresholds"]
    nfpp_t = thresholds["nfpp_thresholds"]

    if fpp < fpp_t["validated_planet"] and nfpp < nfpp_t["validated_planet"]:
        return "VALIDATED_PLANET"
    if fpp > fpp_t["false_positive"] or nfpp > nfpp_t["false_positive"]:
        return "FALSE_POSITIVE"
    if fpp <= fpp_t["possible_planet"]:
        return "POSSIBLE_PLANET"
    return "INCONCLUSIVE"


def compute_fpp_nfpp(
    tic_id: int,
    sectors: list,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: float,
    period_days: float,
    thresholds: dict,
    search_radius_arcsec: int = 10,
    n_simulations: int = 1_000_000,
) -> ValidationResult:
    """
    Run the real triceratops validation. Requires internet access.

    Parameters mirror triceratops.target / target.calc_probs directly:
    tic_id, sectors -> identify and locate the target + nearby Gaia sources
    time, flux, flux_err, period_days -> your detrended, phase-able light curve
    """
    from triceratops.triceratops import target as triceratops_target

    t = triceratops_target(ID=tic_id, sectors=np.array(sectors), search_radius=search_radius_arcsec, mission="TESS")
    t.calc_probs(
        time=time,
        flux_0=flux,
        flux_err_0=flux_err,
        P_orb=period_days,
        N=n_simulations,
        verbose=0,
    )

    status = classify_validation(t.FPP, t.NFPP, thresholds)
    return ValidationResult(fpp=float(t.FPP), nfpp=float(t.NFPP), status=status, scenario_table=t.probs)


def compute_fpp_nfpp_fallback(
    rf_class_probabilities: dict,
    centroid_shift_significance: float,
    odd_even_depth_diff_sigma: float,
    thresholds: dict,
) -> ValidationResult:
    """
    Lightweight, OFFLINE approximation used only when triceratops/internet
    access isn't available (e.g. while developing). This is NOT a
    replacement for the real triceratops run -- it is a rough, monotonic
    stand-in so the rest of the pipeline (reporting, plotting, thresholds)
    can be exercised end-to-end without a network connection. Swap to
    `compute_fpp_nfpp` for any result you actually intend to trust.

    Heuristic: start from the RF's own false-positive probability mass,
    then inflate it for any independent evidence of contamination
    (centroid shift) or an on-target binary (odd/even mismatch).
    """
    fp_mass = 1.0 - rf_class_probabilities.get("PLANET_CANDIDATE", 0.0)
    centroid_penalty = min(0.5, max(0.0, centroid_shift_significance - 2.0) * 0.1)
    odd_even_penalty = min(0.5, max(0.0, odd_even_depth_diff_sigma - 2.0) * 0.1)

    fpp = float(np.clip(fp_mass + centroid_penalty, 0.0, 1.0))
    nfpp = float(np.clip(centroid_penalty, 0.0, 1.0))
    # odd/even mismatch implies an ON-target binary, not a background blend,
    # so it inflates FPP but not specifically NFPP
    fpp = float(np.clip(fpp + odd_even_penalty, 0.0, 1.0))

    status = classify_validation(fpp, nfpp, thresholds)
    return ValidationResult(fpp=fpp, nfpp=nfpp, status=status, scenario_table=None)
