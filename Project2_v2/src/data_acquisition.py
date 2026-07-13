"""
data_acquisition.py
--------------------
Stage 1 of the pipeline: acquire a light curve and put it into a single,
standardized container (`LightCurveData`) that every later stage consumes.

Two ways to get a `LightCurveData`:

1. `download_light_curve(...)`  -> real TESS/Kepler data from MAST via lightkurve.
   Pulls PDCSAP flux, applies the "hard" quality bitmask, normalizes to a
   median baseline. Requires internet access to archive.stsci.edu (MAST).

2. `simulate_light_curve(...)`  -> a synthetic light curve generator used for
   development/testing without network access, and for building the
   labeled training set for the Random Forest classifier. It can inject a
   realistic limb-darkened transit (via `batman`), an eclipsing-binary-like
   V-shaped dip, sinusoidal starspot variability, instrumental jumps, and a
   centroid wobble correlated with transit phase (to simulate a background
   blend).

Both paths return the same `LightCurveData` object so nothing downstream
needs to know which one it came from.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class LightCurveData:
    """Standardized light curve container used across the whole pipeline."""

    time: np.ndarray                       # BTJD / BKJD days
    flux: np.ndarray                        # normalized to median = 1.0
    flux_err: np.ndarray
    target_id: str
    mission: str                            # "TESS" or "Kepler"
    cadence: str = "2min"
    quality: Optional[np.ndarray] = None
    centroid_col: Optional[np.ndarray] = None   # column centroid, pixels
    centroid_row: Optional[np.ndarray] = None   # row centroid, pixels
    stellar_params: dict = field(default_factory=dict)  # teff, logg, radius, mass
    sectors: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)    # ground-truth label for synthetic data, etc.

    def __post_init__(self):
        self.time = np.asarray(self.time, dtype=float)
        self.flux = np.asarray(self.flux, dtype=float)
        self.flux_err = np.asarray(self.flux_err, dtype=float)

    def __len__(self):
        return len(self.time)


# -----------------------------------------------------------------------------
# 1. Real data acquisition from MAST
# -----------------------------------------------------------------------------
def download_light_curve(
    target_id: str,
    mission: str = "TESS",
    author: str = "SPOC",
    cadence: str = "short",
    flux_column: str = "pdcsap_flux",
    quality_bitmask: str = "hard",
) -> LightCurveData:
    """
    Download and lightly clean a light curve from MAST using lightkurve.

    Parameters
    ----------
    target_id : str
        e.g. "TIC 261136679" or "KIC 11442793".
    mission : str
        "TESS" or "Kepler".
    author : str
        Pipeline that produced the light curve, typically "SPOC" (TESS) or
        "Kepler"/"K2" for the Kepler pipeline.
    cadence : str
        "short" (2-min) or "fast" (20-sec) for TESS; "long"/"short" for Kepler.
    flux_column : str
        Which flux column to use. PDCSAP is preferred over raw SAP because it
        has already been corrected with the mission's Cotrending Basis
        Vectors (CBVs), removing common instrumental trends (momentum dumps,
        thermal drift) tied to spacecraft state.
    quality_bitmask : str
        lightkurve quality bitmask name. "hard" excludes cosmic ray hits,
        severe pointing jitter and scattered light, at the cost of a few
        more good cadences than "default".

    Returns
    -------
    LightCurveData
    """
    import lightkurve as lk

    search = lk.search_lightcurve(target_id, mission=mission, author=author, cadence=cadence)
    if len(search) == 0:
        raise RuntimeError(
            f"No light curves found on MAST for {target_id} "
            f"(mission={mission}, author={author}, cadence={cadence}). "
            "This call requires outbound internet access to archive.stsci.edu."
        )

    lc_collection = search.download_all(quality_bitmask=quality_bitmask)
    lc = lc_collection.stitch()  # combine all sectors/quarters into one curve

    flux = np.asarray(lc[flux_column].value, dtype=float)
    flux_err_col = flux_column.replace("flux", "flux_err")
    flux_err = (
        np.asarray(lc[flux_err_col].value, dtype=float)
        if flux_err_col in lc.colnames
        else np.full_like(flux, np.nanstd(flux))
    )
    time = np.asarray(lc.time.value, dtype=float)

    # Normalize to a median baseline (spec: "normalized to a median baseline")
    median_flux = np.nanmedian(flux)
    flux = flux / median_flux
    flux_err = flux_err / median_flux

    # Drop NaNs introduced by data gaps / quality masking
    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err)

    centroid_col = (
        np.asarray(lc["mom_centr1"].value, dtype=float) if "mom_centr1" in lc.colnames else None
    )
    centroid_row = (
        np.asarray(lc["mom_centr2"].value, dtype=float) if "mom_centr2" in lc.colnames else None
    )
    quality = np.asarray(lc["quality"].value) if "quality" in lc.colnames else None

    stellar_params = {}
    try:
        stellar_params = {
            "teff": lc.meta.get("TEFF"),
            "logg": lc.meta.get("LOGG"),
            "radius": lc.meta.get("RADIUS"),
            "tmag_or_kepmag": lc.meta.get("TESSMAG", lc.meta.get("KEPMAG")),
        }
    except Exception:
        warnings.warn("Could not parse stellar parameters from light curve header.")

    sector_attr = getattr(lc_collection, "sector", None)
    sectors_list = list(np.atleast_1d(sector_attr)) if sector_attr is not None else []

    return LightCurveData(
        time=time[good],
        flux=flux[good],
        flux_err=flux_err[good],
        target_id=str(target_id),
        mission=mission,
        cadence=cadence,
        quality=quality[good] if quality is not None else None,
        centroid_col=centroid_col[good] if centroid_col is not None else None,
        centroid_row=centroid_row[good] if centroid_row is not None else None,
        stellar_params=stellar_params,
        sectors=sectors_list,
    )


# -----------------------------------------------------------------------------
# 2. Synthetic light curve generator (offline development / RF training data)
# -----------------------------------------------------------------------------
def simulate_light_curve(
    label: str = "PLANET_CANDIDATE",
    baseline_days: float = 27.0,
    cadence_minutes: float = 2.0,
    period_days: Optional[float] = None,
    rp_rs: Optional[float] = None,
    impact_param: Optional[float] = None,
    stellar_radius_rsun: float = 1.0,
    stellar_teff: float = 5700.0,
    stellar_logg: float = 4.4,
    noise_ppm: float = 200.0,
    seed: Optional[int] = None,
) -> LightCurveData:
    """
    Build a synthetic light curve for one of the six top-level classes used
    by the classifier. This lets the whole pipeline run end-to-end without
    needing internet access to MAST, and lets `scripts/generate_training_set.py`
    build a labeled dataset for the Random Forest.

    NOTE: this is a teaching/testing aid, not a substitute for real labeled
    data. See the README for which real catalogs to swap this out for.
    """
    import batman

    rng = np.random.default_rng(seed)
    cadence_days = cadence_minutes / (60.0 * 24.0)
    time = np.arange(0.0, baseline_days, cadence_days)
    n = len(time)
    flux = np.ones(n)
    centroid_col = rng.normal(0, 0.001, n)
    centroid_row = rng.normal(0, 0.001, n)
    quality = np.zeros(n, dtype=int)
    meta = {"true_label": label}

    period_days = period_days or rng.uniform(1.5, 12.0)
    rp_rs = rp_rs or rng.uniform(0.02, 0.05)
    impact_param = impact_param if impact_param is not None else rng.uniform(0.0, 0.6)

    def add_transit_model(rp_over_rs, b, secondary_depth_frac=0.0, t0=None):
        """Inject a batman-modeled limb-darkened transit (+ optional faint
        secondary eclipse at phase 0.5, used for EB-like signals)."""
        t0 = t0 if t0 is not None else rng.uniform(0, period_days)
        params = batman.TransitParams()
        params.t0 = t0
        params.per = period_days
        params.rp = rp_over_rs
        a_over_rs = max(3.0, 17.0 * (stellar_radius_rsun ** -1.0))
        params.a = a_over_rs
        inc = np.degrees(np.arccos(min(b, 0.99) / a_over_rs))
        params.inc = inc
        params.ecc = 0.0
        params.w = 90.0
        params.limb_dark = "quadratic"
        params.u = [0.3, 0.2]
        model = batman.TransitModel(params, time)
        transit_flux = model.light_curve(params)
        result = transit_flux.copy()
        if secondary_depth_frac > 0:
            sec_params = batman.TransitParams()
            sec_params.t0 = t0 + period_days / 2.0
            sec_params.per = period_days
            sec_params.rp = np.sqrt(secondary_depth_frac)
            sec_params.a = a_over_rs
            sec_params.inc = inc
            sec_params.ecc = 0.0
            sec_params.w = 90.0
            sec_params.limb_dark = "quadratic"
            sec_params.u = [0.1, 0.1]
            sec_model = batman.TransitModel(sec_params, time)
            result += sec_model.light_curve(sec_params) - 1.0
        return result, t0

    if label == "PLANET_CANDIDATE":
        transit_flux, t0 = add_transit_model(rp_rs, impact_param)
        flux *= transit_flux

    elif label == "ECLIPSING_BINARY_ONTARGET":
        # Deeper eclipse, deliberately drawn into the grazing regime
        # (b > 1 - Rp/Rs, i.e. the companion's disk never fully overlaps the
        # star) so the eclipse is genuinely V-shaped rather than flat-
        # bottomed -- a real grazing EB never reaches "totality".
        eb_depth = rng.uniform(0.08, 0.30)
        eb_rp = np.sqrt(eb_depth)
        b = rng.uniform(min(0.97, 1.0 - eb_rp + 0.05), 0.99)
        transit_flux, t0 = add_transit_model(eb_rp, b, secondary_depth_frac=eb_depth * 0.4)
        flux *= transit_flux

    elif label == "BACKGROUND_BLEND":
        # Deep, V-shaped dip from a background EB diluted into the aperture
        # (again deliberately drawn into the grazing regime), with a
        # centroid shift correlated with the eclipse phase.
        eb_depth = rng.uniform(0.005, 0.03)
        eb_rp = np.sqrt(eb_depth)
        b = rng.uniform(min(0.98, 1.0 - eb_rp + 0.02), 0.995)
        transit_flux, t0 = add_transit_model(eb_rp, b)
        flux *= transit_flux
        in_dip = transit_flux < 0.999
        shift = (1.0 - transit_flux) * rng.uniform(2.0, 6.0)
        centroid_col += shift
        centroid_row += shift * rng.uniform(0.3, 1.0)

    elif label == "STELLAR_VARIABILITY":
        # Sinusoidal rotational/starspot modulation, no discrete transit
        rot_period = rng.uniform(2.0, 15.0)
        amp = rng.uniform(0.002, 0.02)
        flux *= 1.0 + amp * np.sin(2 * np.pi * time / rot_period)
        flux *= 1.0 + 0.3 * amp * np.sin(4 * np.pi * time / rot_period + 0.7)
        meta["true_label"] = label

    elif label == "INSTRUMENTAL_FALSE_POSITIVE":
        # Step discontinuities / ramps mimicking momentum dumps & systematics,
        # occasionally lining up with a shallow "dip" that is purely instrumental
        n_jumps = rng.integers(2, 5)
        for _ in range(n_jumps):
            jump_idx = rng.integers(0, n)
            jump_size = rng.uniform(-0.01, 0.01)
            flux[jump_idx:] += jump_size
        # mark a chunk of cadences with a bad quality flag, coincident with a dip
        bad_start = rng.integers(0, max(1, n - 200))
        bad_len = rng.integers(20, 150)
        quality[bad_start: bad_start + bad_len] = 1
        flux[bad_start: bad_start + bad_len] *= 1.0 - rng.uniform(0.005, 0.02)

    elif label == "OTHER_UNKNOWN":
        # Single, non-periodic shallow event (asteroid crossing / satellite
        # glint / one-off junk) -- a single dip, never repeats.
        dip_center = rng.uniform(baseline_days * 0.2, baseline_days * 0.8)
        dip_width = rng.uniform(0.01, 0.1)
        depth = rng.uniform(0.002, 0.02)
        flux -= depth * np.exp(-0.5 * ((time - dip_center) / dip_width) ** 2)

    else:
        raise ValueError(f"Unknown synthetic label: {label}")

    # Common: white noise + occasional data gaps (any class can have these)
    flux += rng.normal(0, noise_ppm * 1e-6, n)
    n_gaps = rng.integers(0, 3)
    keep = np.ones(n, dtype=bool)
    for _ in range(n_gaps):
        gap_start = rng.integers(0, n)
        gap_len = rng.integers(10, 200)
        keep[gap_start: gap_start + gap_len] = False

    flux_err = np.full(n, noise_ppm * 1e-6)

    return LightCurveData(
        time=time[keep],
        flux=flux[keep],
        flux_err=flux_err[keep],
        target_id=f"SYNTH-{rng.integers(1_000_000, 9_999_999)}",
        mission="SYNTHETIC",
        cadence=f"{cadence_minutes}min",
        quality=quality[keep],
        centroid_col=centroid_col[keep],
        centroid_row=centroid_row[keep],
        stellar_params={
            "teff": stellar_teff,
            "logg": stellar_logg,
            "radius": stellar_radius_rsun,
        },
        meta=meta,
    )
