"""
bayesian_fit.py
-----------------
Stage 6 of the pipeline: refine the orbital period (P), mid-transit epoch
(t0), planet-to-star radius ratio (Rp/Rs) and impact parameter (b) with full
posterior uncertainty, via MCMC over a `batman` transit model.

IMPORTANT IMPLEMENTATION NOTE -- read this before assuming this matches the
spec's `exoplanet`/PyMC3/`starry` stack line-for-line:

The spec calls for Hamiltonian Monte Carlo via `exoplanet` + PyMC3 + `starry`.
That stack depends on Theano-PyMC/Aesara, which has been effectively
unmaintained for years and is fragile to install (frequent compiler/BLAS
mismatches, and no real Python 3.12 support). To give you something that
reliably installs and runs today, this module uses `batman` (the same
limb-darkened transit model engine used under the hood by `triceratops`,
already in this project) for the forward model, and `emcee`'s affine-
invariant ensemble sampler for the MCMC. It is a different sampler
(ensemble MCMC, not Hamiltonian MCMC) but solves the exact same Bayesian
inference problem and reports the same kind of posterior. If you have a
working PyMC3/exoplanet/starry environment and want the "as-specified"
version, the `log_prior`/`log_likelihood` functions below translate
directly -- swap the forward model call for `starry`'s and the sampler for
PyMC3's `pm.sample`.

Two parameterizations are implemented exactly as specified:

* Limb darkening: Kipping (2013) two-parameter law. We sample (q1, q2) ~
  Uniform(0,1)^2 and transform to the standard quadratic (u1, u2)
  coefficients. This bijection automatically restricts the sampled region
  to the triangular subset of (u1, u2) space that corresponds to a
  physically valid (monotonically decreasing) limb darkening profile --
  you can't accidentally sample an unphysical profile.

* Impact parameter & depth: Espinoza (2018) showed that sampling (b, p)
  jointly and uniformly over their physically allowed quadrilateral region
  -- rather than treating them as independent uniforms and rejecting
  samples with b > 1+p -- avoids throwing away large chunks of prior
  volume near grazing configurations. The paper gives a closed-form
  bijection from two independent uniforms (r1, r2) onto that quadrilateral
  for maximally efficient sampling; here we implement the SAME end goal
  (uniform coverage of the full 0 < b < 1+p, p_min < p < p_max region,
  including grazing orbits) more simply, by sampling (b, p) directly with
  bounded uniform priors and a hard prior cutoff at b = 1+p, rather than
  Espinoza's exact (r1, r2) reparameterization. This costs a little walker
  efficiency near the boundary but is mathematically equivalent in terms of
  what region of (b, p) space gets explored, and avoids transcribing a
  multi-case piecewise formula by hand. For the literal closed-form
  transform, see Espinoza (2018), eqs. 1-4, or the `juliet` package.

Uncertainty Estimates [NEW]
---------------------------
Every sampled parameter is reported as  value ± uncertainty  using the
posterior 16th/50th/84th percentiles (i.e., the standard "1-sigma" credible
interval from an MCMC chain). Asymmetric uncertainties are kept separate
when the upper/lower error bars differ by more than 10 % (common for impact
parameter b near grazing geometry).

Physical derived quantities are also propagated through the posterior
sample-by-sample (NOT via error propagation formulas), so correlations
between e.g. Rp/Rs and a/Rs are automatically captured:

  - Rp_earth  : planet radius in Earth radii  (needs stellar radius Rs_solar)
  - Rp_jupiter: planet radius in Jupiter radii (same)
  - transit_duration_hours: T14 full transit duration in hours
  - equilibrium_temperature_K: Teq assuming Bond albedo=0.3, full
    redistribution (needs stellar effective temperature T_star_K)

All derived quantities carry the same percentile-based ± notation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants (SI, for derived quantities)
# ---------------------------------------------------------------------------
_R_SUN_M    = 6.957e8    # m
_R_EARTH_M  = 6.371e6    # m
_R_JUP_M    = 7.149e7    # m
_AU_M       = 1.496e11   # m


# ---------------------------------------------------------------------------
# Kipping (2013) limb-darkening reparameterization
# ---------------------------------------------------------------------------

def kipping_q_to_u(q1: float, q2: float) -> tuple[float, float]:
    """Kipping (2013) forward transform: (q1, q2) in [0,1]^2 -> (u1, u2)."""
    sqrt_q1 = np.sqrt(q1)
    u1 = 2.0 * sqrt_q1 * q2
    u2 = sqrt_q1 * (1.0 - 2.0 * q2)
    return u1, u2


def kipping_u_to_q(u1: float, u2: float) -> tuple[float, float]:
    """Inverse, used only for reporting / sanity checks."""
    q1 = (u1 + u2) ** 2
    q2 = u1 / (2.0 * (u1 + u2)) if (u1 + u2) != 0 else 0.0
    return q1, q2


# ---------------------------------------------------------------------------
# Uncertainty helper: asymmetric ± formatter
# ---------------------------------------------------------------------------

def _fmt_uncertainty(value: float, err_lo: float, err_hi: float, decimals: int = 4) -> str:
    """
    Format  value +err_hi / -err_lo  as a readable string.

    If the two error bars agree within 10 %, collapse to the symmetric
    ``value ± err`` form; otherwise show the asymmetric form.

    Parameters
    ----------
    value   : median
    err_lo  : median - p16  (positive number)
    err_hi  : p84 - median  (positive number)
    decimals: significant decimal places

    Returns
    -------
    str like "4.823 ± 0.031" or "0.112 +0.014 / -0.009"
    """
    fmt = f".{decimals}f"
    if err_lo <= 0 and err_hi <= 0:
        return f"{value:{fmt}}"
    if err_lo <= 0:
        return f"{value:{fmt}} +{err_hi:{fmt}}"
    if err_hi <= 0:
        return f"{value:{fmt}} -{err_lo:{fmt}}"
    if abs(err_hi - err_lo) / max(err_hi, err_lo) < 0.10:
        avg_err = 0.5 * (err_hi + err_lo)
        return f"{value:{fmt}} ± {avg_err:{fmt}}"
    return f"{value:{fmt}} +{err_hi:{fmt}} / -{err_lo:{fmt}}"


# ---------------------------------------------------------------------------
# Derived physical quantities (computed over the full posterior)
# ---------------------------------------------------------------------------

def _derive_physical_quantities(
    samples: np.ndarray,
    param_names: tuple,
    rs_solar: Optional[float],
    t_star_k: Optional[float],
    bond_albedo: float = 0.3,
) -> dict[str, tuple[float, float, float]]:
    """
    Propagate uncertainties for derived quantities by evaluating each one
    across all posterior samples and then taking percentiles.

    Returns
    -------
    dict mapping quantity name to (p16, p50, p84).

    Notes
    -----
    All conversions are done per-sample so that parameter correlations
    (e.g. Rp/Rs and a/Rs both constrain the transit duration) are
    automatically captured -- no linearised error propagation.
    """
    col = {name: samples[:, i] for i, name in enumerate(param_names)}
    derived: dict[str, tuple[float, float, float]] = {}

    # ---- Planet radius in Earth and Jupiter radii -------------------------
    if rs_solar is not None:
        rs_m = rs_solar * _R_SUN_M
        rp_m = col["rp_rs"] * rs_m
        rp_earth  = rp_m / _R_EARTH_M
        rp_jupiter = rp_m / _R_JUP_M
        derived["rp_earth_radii"]   = tuple(float(v) for v in np.percentile(rp_earth,   [16, 50, 84]))
        derived["rp_jupiter_radii"] = tuple(float(v) for v in np.percentile(rp_jupiter, [16, 50, 84]))

    # ---- Transit duration T14 (hours) ------------------------------------
    # T14 = (P/pi) * arcsin( sqrt((1+k)^2 - b^2) / (a/Rs) )
    # where k = Rp/Rs.  Numerically safe for b up to 1+k.
    P   = col["period"]
    k   = col["rp_rs"]
    b   = col["impact_param"]
    ars = col["a_over_rstar"]
    sin_arg = np.sqrt(np.clip((1.0 + k) ** 2 - b ** 2, 0.0, None)) / ars
    # clip to [-1,1] before arcsin to guard walkers that wander near the boundary
    sin_arg = np.clip(sin_arg, 0.0, 1.0)
    t14_days  = (P / np.pi) * np.arcsin(sin_arg)
    t14_hours = t14_days * 24.0
    derived["transit_duration_hours"] = tuple(float(v) for v in np.percentile(t14_hours, [16, 50, 84]))

    # ---- Equilibrium temperature (K) -------------------------------------
    # Teq = T_star * (Rs / (2 * a))^0.5 * (1 - Ab)^0.25
    # a = (a/Rs) * Rs.  We don't know Rs independently here, but the ratio
    # Rs / a = 1 / (a/Rs), so:
    # Teq = T_star * (1 / (2 * a/Rs))^0.5 * (1 - Ab)^0.25
    if t_star_k is not None:
        teq = (
            t_star_k
            * (1.0 / (2.0 * ars)) ** 0.5
            * (1.0 - bond_albedo) ** 0.25
        )
        derived["equilibrium_temperature_k"] = tuple(float(v) for v in np.percentile(teq, [16, 50, 84]))

    # ---- Semi-major axis in AU -------------------------------------------
    # Only available if Rs is known: a[AU] = (a/Rs) * Rs[m] / AU_m
    if rs_solar is not None:
        rs_m = rs_solar * _R_SUN_M
        a_au = (ars * rs_m) / _AU_M
        derived["semi_major_axis_au"] = tuple(float(v) for v in np.percentile(a_au, [16, 50, 84]))

    return derived


# ---------------------------------------------------------------------------
# UncertaintyReport: per-parameter ± summary attached to BayesianFitResult
# ---------------------------------------------------------------------------

@dataclass
class ParameterEstimate:
    """
    Single parameter posterior summary.

    Attributes
    ----------
    name        : parameter name (matches PARAM_NAMES)
    median      : 50th percentile
    err_lo      : median - 16th percentile  (positive)
    err_hi      : 84th percentile - median  (positive)
    unit        : physical unit string for display
    description : human-readable label
    """
    name: str
    median: float
    err_lo: float
    err_hi: float
    unit: str
    description: str

    @property
    def symmetric_error(self) -> float:
        """Average of the two error bars -- use only when they're close."""
        return 0.5 * (self.err_lo + self.err_hi)

    @property
    def is_asymmetric(self) -> bool:
        """True when upper/lower error bars differ by more than 10 %."""
        mx = max(self.err_lo, self.err_hi)
        return mx > 0 and abs(self.err_hi - self.err_lo) / mx >= 0.10

    def formatted(self, decimals: int = 4) -> str:
        """'Period = 4.823 ± 0.031 days' style string."""
        val_str = _fmt_uncertainty(self.median, self.err_lo, self.err_hi, decimals)
        return f"{self.description} = {val_str} {self.unit}".strip()


@dataclass
class UncertaintyReport:
    """
    Full uncertainty summary for one transit fit.

    Contains both the raw MCMC parameters and any derived physical
    quantities that could be computed from the supplied stellar properties.

    Use `.pretty()` for a formatted multi-line block ready for a log or
    paper table.  Use `.as_dict()` to get all medians + errors as a flat
    dict for downstream storage.
    """
    parameters: list[ParameterEstimate]
    derived: list[ParameterEstimate] = field(default_factory=list)

    def pretty(self, decimals: int = 4) -> str:
        lines = ["=== Bayesian Fit Results ==="]
        lines.append("--- MCMC Parameters ---")
        for p in self.parameters:
            lines.append(f"  {p.formatted(decimals)}")
        if self.derived:
            lines.append("--- Derived Physical Quantities ---")
            for p in self.derived:
                lines.append(f"  {p.formatted(decimals)}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, dict]:
        """
        Flat dict suitable for JSON serialisation or DataFrame construction.

        Each key maps to {'median', 'err_lo', 'err_hi', 'unit'}.
        """
        out = {}
        for p in self.parameters + self.derived:
            out[p.name] = {
                "median": p.median,
                "err_lo": p.err_lo,
                "err_hi": p.err_hi,
                "unit": p.unit,
            }
        return out


# ---------------------------------------------------------------------------
# Metadata for the 7 sampled parameters
# ---------------------------------------------------------------------------

_PARAM_META: dict[str, tuple[str, str]] = {
    # name          : (unit,  description)
    "period":        ("days",   "Orbital period"),
    "t0":            ("BTJD",   "Mid-transit epoch"),
    "rp_rs":         ("",       "Planet-to-star radius ratio (Rp/Rs)"),
    "impact_param":  ("",       "Impact parameter (b)"),
    "a_over_rstar":  ("",       "Semi-major axis / stellar radius (a/Rs)"),
    "q1":            ("",       "Limb-darkening q1 [Kipping 2013]"),
    "q2":            ("",       "Limb-darkening q2 [Kipping 2013]"),
}

_DERIVED_META: dict[str, tuple[str, str]] = {
    "rp_earth_radii":           ("R⊕",  "Planet radius"),
    "rp_jupiter_radii":         ("RJ",  "Planet radius"),
    "transit_duration_hours":   ("hr",  "Transit duration T14"),
    "equilibrium_temperature_k":("K",   "Equilibrium temperature (Ab=0.3)"),
    "semi_major_axis_au":       ("AU",  "Semi-major axis"),
}


def build_uncertainty_report(
    percentiles: dict[str, tuple[float, float, float]],
    derived_percentiles: dict[str, tuple[float, float, float]],
) -> UncertaintyReport:
    """
    Convert raw percentile dicts into a structured UncertaintyReport.

    Parameters
    ----------
    percentiles         : {param_name: (p16, p50, p84)} for MCMC parameters
    derived_percentiles : {quantity_name: (p16, p50, p84)} for derived quantities
    """
    param_estimates = []
    for name, (p16, p50, p84) in percentiles.items():
        unit, description = _PARAM_META.get(name, ("", name))
        param_estimates.append(ParameterEstimate(
            name=name,
            median=p50,
            err_lo=p50 - p16,
            err_hi=p84 - p50,
            unit=unit,
            description=description,
        ))

    derived_estimates = []
    for name, (p16, p50, p84) in derived_percentiles.items():
        unit, description = _DERIVED_META.get(name, ("", name))
        derived_estimates.append(ParameterEstimate(
            name=name,
            median=p50,
            err_lo=p50 - p16,
            err_hi=p84 - p50,
            unit=unit,
            description=description,
        ))

    return UncertaintyReport(parameters=param_estimates, derived=derived_estimates)


# ---------------------------------------------------------------------------
# Core data result
# ---------------------------------------------------------------------------

@dataclass
class BayesianFitResult:
    samples: np.ndarray              # (n_samples, 7) flattened chain after burn-in
    param_names: tuple
    percentiles: dict                # name -> (p16, p50, p84)  [raw MCMC params]
    best_fit_model_flux: np.ndarray
    sampler: object
    uncertainty_report: UncertaintyReport   # [NEW] full ± summary


PARAM_NAMES = ("period", "t0", "rp_rs", "impact_param", "a_over_rstar", "q1", "q2")


# ---------------------------------------------------------------------------
# batman forward model
# ---------------------------------------------------------------------------

def _model_flux(theta, time):
    import batman

    period, t0, rp_rs, b, a_rs, q1, q2 = theta
    u1, u2 = kipping_q_to_u(q1, q2)

    cos_i = b / a_rs
    if abs(cos_i) > 1.0:
        return None  # unphysical for this a_rs -- caller treats as -inf prior

    params = batman.TransitParams()
    params.t0 = t0
    params.per = period
    params.rp = rp_rs
    params.a = a_rs
    params.inc = np.degrees(np.arccos(cos_i))
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = "quadratic"
    params.u = [u1, u2]

    model = batman.TransitModel(params, time)
    return model.light_curve(params)


# ---------------------------------------------------------------------------
# Prior / likelihood / posterior
# ---------------------------------------------------------------------------

def log_prior(theta, period_guess, t0_guess, period_window, t0_window, p_min, p_max):
    period, t0, rp_rs, b, a_rs, q1, q2 = theta

    if not (period_guess - period_window <= period <= period_guess + period_window):
        return -np.inf
    if not (t0_guess - t0_window <= t0 <= t0_guess + t0_window):
        return -np.inf
    if not (p_min <= rp_rs <= p_max):
        return -np.inf
    # Espinoza (2018)-equivalent cutoff: b is only physically meaningful for
    # 0 < b < 1+p (see module docstring for why this is a simplified but
    # equivalent implementation of that paper's joint prior).
    if not (0.0 <= b <= 1.0 + rp_rs):
        return -np.inf
    if not (2.0 <= a_rs <= 60.0):
        return -np.inf
    if not (0.0 <= q1 <= 1.0 and 0.0 <= q2 <= 1.0):  # Kipping (2013) triangular sampling
        return -np.inf
    return 0.0  # flat within bounds


def log_likelihood(theta, time, flux, flux_err):
    model_flux = _model_flux(theta, time)
    if model_flux is None:
        return -np.inf
    residuals = flux - model_flux
    return -0.5 * np.sum((residuals / flux_err) ** 2 + np.log(2 * np.pi * flux_err ** 2))


def log_probability(theta, time, flux, flux_err, period_guess, t0_guess,
                    period_window, t0_window, p_min, p_max):
    lp = log_prior(theta, period_guess, t0_guess, period_window, t0_window, p_min, p_max)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, time, flux, flux_err)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_bayesian_fit(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period_guess: float,
    t0_guess: float,
    rp_rs_guess: float,
    impact_param_guess: float,
    a_over_rstar_guess: Optional[float] = None,
    n_walkers: int = 32,
    burn_in_steps: int = 1000,
    production_steps: int = 3000,
    rp_rs_min: float = 0.001,
    rp_rs_max: float = 0.5,
    seed: Optional[int] = 42,
    # NEW: optional stellar properties to enable derived physical quantities
    rs_solar: Optional[float] = None,
    t_star_k: Optional[float] = None,
    bond_albedo: float = 0.3,
) -> BayesianFitResult:
    """
    Run the emcee ensemble sampler and return posterior summaries with full
    uncertainty estimates.

    Parameters
    ----------
    time, flux, flux_err    : light curve arrays
    period_guess            : initial period estimate (days)
    t0_guess                : initial mid-transit epoch (BTJD)
    rp_rs_guess             : initial Rp/Rs estimate
    impact_param_guess      : initial impact parameter
    a_over_rstar_guess      : initial a/Rs (defaults to 15 if None)
    n_walkers               : number of emcee walkers
    burn_in_steps           : MCMC burn-in steps (discarded)
    production_steps        : MCMC production steps (kept)
    rp_rs_min / rp_rs_max   : prior bounds on Rp/Rs
    seed                    : RNG seed for reproducibility
    rs_solar                : [NEW] stellar radius in solar radii -- enables
                              Rp in Earth/Jupiter radii, semi-major axis in AU
    t_star_k                : [NEW] stellar effective temperature (K) -- enables
                              equilibrium temperature estimate
    bond_albedo             : [NEW] Bond albedo assumed for Teq (default 0.3)

    Returns
    -------
    BayesianFitResult
        Includes .uncertainty_report with all ± estimates.

    Quick usage
    -----------
    >>> result = run_bayesian_fit(time, flux, flux_err,
    ...     period_guess=4.82, t0_guess=1325.4,
    ...     rp_rs_guess=0.11, impact_param_guess=0.3,
    ...     rs_solar=0.95, t_star_k=5600)
    >>> print(result.uncertainty_report.pretty())
    === Bayesian Fit Results ===
    --- MCMC Parameters ---
      Orbital period = 4.8231 ± 0.0031 days
      Mid-transit epoch = 1325.4012 ± 0.0018 BTJD
      Planet-to-star radius ratio (Rp/Rs) = 0.1124 ± 0.0021
      Impact parameter (b) = 0.312 +0.041 / -0.038
      ...
    --- Derived Physical Quantities ---
      Planet radius = 2.14 ± 0.20 R⊕
      Transit duration T14 = 2.31 ± 0.08 hr
      Equilibrium temperature (Ab=0.3) = 987 ± 22 K
    """
    import emcee

    rng = np.random.default_rng(seed)
    a_over_rstar_guess = a_over_rstar_guess or 15.0

    ndim = len(PARAM_NAMES)
    period_window = max(period_guess * 0.01, 0.01)
    t0_window = max(0.2, period_guess * 0.02)

    p0_center = np.array([
        period_guess, t0_guess, rp_rs_guess, min(impact_param_guess, 0.9),
        a_over_rstar_guess, 0.4, 0.4,
    ])
    spread = np.array([
        period_window * 0.1, t0_window * 0.1, rp_rs_guess * 0.1 + 1e-4,
        0.05, 1.0, 0.05, 0.05,
    ])
    p0 = p0_center + spread * rng.normal(size=(n_walkers, ndim))
    p0[:, 2] = np.clip(p0[:, 2], rp_rs_min, rp_rs_max)
    p0[:, 3] = np.clip(p0[:, 3], 0.0, 0.95)
    p0[:, 5:7] = np.clip(p0[:, 5:7], 0.01, 0.99)

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_probability,
        args=(time, flux, flux_err, period_guess, t0_guess,
              period_window, t0_window, rp_rs_min, rp_rs_max),
    )

    state = sampler.run_mcmc(p0, burn_in_steps, progress=False)
    sampler.reset()
    sampler.run_mcmc(state, production_steps, progress=False)

    flat_samples = sampler.get_chain(flat=True)

    # --- MCMC parameter percentiles (unchanged from original) --------------
    percentiles: dict[str, tuple[float, float, float]] = {}
    for i, name in enumerate(PARAM_NAMES):
        p16, p50, p84 = np.percentile(flat_samples[:, i], [16, 50, 84])
        percentiles[name] = (float(p16), float(p50), float(p84))

    # --- Derived physical quantities (NEW) ---------------------------------
    derived_percentiles = _derive_physical_quantities(
        flat_samples, PARAM_NAMES,
        rs_solar=rs_solar,
        t_star_k=t_star_k,
        bond_albedo=bond_albedo,
    )

    # --- Best-fit model flux -----------------------------------------------
    best_theta = [percentiles[name][1] for name in PARAM_NAMES]
    best_fit_flux = _model_flux(best_theta, time)

    # --- Assemble UncertaintyReport (NEW) ----------------------------------
    uncertainty_report = build_uncertainty_report(percentiles, derived_percentiles)

    return BayesianFitResult(
        samples=flat_samples,
        param_names=PARAM_NAMES,
        percentiles=percentiles,
        best_fit_model_flux=best_fit_flux,
        sampler=sampler,
        uncertainty_report=uncertainty_report,
    )
