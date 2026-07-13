# Exoplanet Detection & Classification Pipeline (TESS / Kepler)

An end-to-end pipeline that takes a light curve, removes stellar noise,
searches for periodic transit signals, classifies what's causing any signal
found (genuine planet vs. one of several false-positive sources), fits
physical parameters with full posterior uncertainty, and produces a
publication-style diagnostic plot.

It implements the 8-stage architecture from the project spec, with two
deliberate, clearly-documented substitutions explained below: a **Random
Forest** in place of the spec's multi-branch CNN, and **batman + emcee** in
place of `exoplanet`/PyMC3/`starry` for the Bayesian fit.

## Pipeline stages

| # | Stage | Module | Implements |
|---|-------|--------|------------|
| 1 | Data acquisition | `src/data_acquisition.py` | lightkurve + MAST, PDCSAP flux, hard quality bitmask, median normalization. Also a synthetic light curve generator for offline dev/testing. |
| 2 | Detrending | `src/detrending.py` | wotan, Tukey's biweight, window = 3x transit duration. |
| 3 | Detection | `src/detection.py` | Transit Least Squares (TLS), SDE/MES significance, TCE flagging (SDE>7.0 or MES>7.1). |
| 4 | Feature extraction | `src/feature_extraction.py` | Translates the spec's 5 CNN branches (global / local / odd-even / centroid / stellar) into ~24 scalar engineered features. |
| 5 | Classification | `src/classification.py` | Random Forest, 6 classes, GroupKFold by star ID, plus a rule-based refinement step down into your full false-positive taxonomy. |
| 6 | Bayesian fit | `src/bayesian_fit.py` | emcee ensemble MCMC over a `batman` transit model. Kipping (2013) q1/q2 limb darkening, Espinoza (2018)-style joint (b, Rp/Rs) prior. |
| 7 | Validation | `src/validation.py` | `triceratops` FPP/NFPP, with an offline heuristic fallback when there's no internet access. |
| 8 | Visualization | `src/visualize.py` | Multi-panel diagnostic plot: full light curve + trend, phase-folded local view with posterior bands, centroid motion, text annotations. |

`src/pipeline.py` wires all eight stages together. `run_pipeline.py` (project
root) is the CLI you actually run.

## Quick start

```bash
pip install -r requirements.txt          # see "Environment notes" below first
python run_pipeline.py --synthetic PLANET_CANDIDATE        # offline, no internet needed
python run_pipeline.py --synthetic BACKGROUND_BLEND --seed 7
```

This works immediately with no trained model and no internet access -- it
simulates a light curve, runs it through every stage, and writes a
diagnostic PNG to `outputs/`. `outputs/example_diagnostic_plot.png` in this
repo is a sample of what that looks like (full light curve, phase-folded fit
with posterior band, centroid panel, text summary).

To train the Random Forest before running on real targets:

```bash
python scripts/generate_training_set.py --smoke-test     # ~3 min, verifies everything works
python scripts/generate_training_set.py                  # full bootstrap set, ~40 stars/class (see runtime note in the script)
python scripts/train_random_forest.py
python run_pipeline.py --synthetic PLANET_CANDIDATE       # now uses the trained model
```

To run on a real target (needs internet access to MAST):

```bash
python run_pipeline.py --target "TIC 261136679" --mission TESS
python run_pipeline.py --target "TIC 261136679" --mission TESS --validate   # also needs internet, for triceratops
```

## Your false-positive taxonomy -> the 6 model classes

The Random Forest predicts 6 top-level classes; `classification.py`'s
`CLASS_TAXONOMY_MAP` then maps each one down into your full list, and
`refine_v_shape_subclass()` picks a specific fine-grained label using
auditable rules on the engineered features (centroid shift, depth vs.
stellar radius, odd/even mismatch, flat-bottom fraction, etc.):

* **PLANET_CANDIDATE** -> genuine transiting planet (U-shaped, flat-bottomed)
* **ECLIPSING_BINARY_ONTARGET** -> Eclipsing Binary Stars, Grazing Eclipsing Binaries, Triple Star Systems, Transiting Brown Dwarfs
* **BACKGROUND_BLEND** -> Background Eclipsing Binaries, Stellar Blending/Contamination
* **STELLAR_VARIABILITY** -> Variable Stars, Starspots, Circumstellar Dust Disks
* **INSTRUMENTAL_FALSE_POSITIVE** -> Detector Response Issues, Spacecraft Attitude Problems, Radiation Hits, Thermal Fluctuations, Readout Artifacts, CCD Grain Defects, Data Gaps, Aperture/Background Subtraction Errors, Instrumental Systematics, Machinery Issues
* **OTHER_UNKNOWN** -> Asteroids, Satellite Reflections, Cosmic Events, Junk/Unclassified, Unknown Phenomena

Honest caveat: several of your finest-grained labels within
INSTRUMENTAL_FALSE_POSITIVE (e.g. "machinery issues" vs. "thermal
fluctuations") and OTHER_UNKNOWN (e.g. "asteroid" vs. "satellite
reflection") aren't distinguishable from light-curve + centroid data alone
-- they'd need spacecraft engineering telemetry or external ephemeris
cross-matching that's out of scope here. The code groups those under the
nearest distinguishable parent and says so in a comment, rather than
pretending to a precision the data doesn't support.

## Why Random Forest instead of the spec's CNN

Each CNN branch (global view, local view, odd/even, centroid, stellar
params) is translated into a handful of named scalar features instead of a
raw binned array -- see `feature_extraction.py`. This isn't just "the
Random Forest equivalent" -- it's a real architectural choice with a
specific upside for this exact dataset combination: scalar diagnostic
features (flat-bottom fraction, odd/even depth-difference significance,
centroid-shift significance, depth-vs-stellar-radius consistency, etc.)
generalize across Kepler and TESS much better than raw flux arrays do,
because the two missions differ in cadence, baseline length and noise
properties. A CNN trained on Kepler's fixed-length, fixed-cadence arrays
doesn't transfer cleanly to TESS's shorter, different-cadence sectors
without real work; engineered scalar features sidestep that. This is also
the same idea behind the real Kepler "Robovetter"/Autovetter features.

## Why batman + emcee instead of exoplanet/PyMC3/starry

The spec calls for HMC via `exoplanet` + PyMC3 + `starry`. That stack
depends on Theano-PyMC/Aesara, which has been effectively unmaintained for
years, is fragile to install (frequent BLAS/compiler mismatches), and has
no real Python 3.12 support. `bayesian_fit.py` uses `batman` for the
forward transit model (the same engine triceratops itself uses internally)
and `emcee`'s affine-invariant ensemble sampler for the MCMC -- a different
sampler family (ensemble MCMC, not Hamiltonian MCMC) solving the exact same
Bayesian inference problem, reliably installable today. The two
specialized parameterizations from the spec are both implemented:

* **Kipping (2013)** q1/q2 limb-darkening reparameterization -- implemented
  exactly: `u1 = 2*sqrt(q1)*q2`, `u2 = sqrt(q1)*(1-2*q2)`, sampled as
  q1, q2 ~ Uniform(0,1)^2.
* **Espinoza (2018)** joint (b, Rp/Rs) prior -- implemented as a
  *documented simplification*: rather than transcribing the paper's
  closed-form (r1, r2) -> (b, p) bijection by hand (and risking getting a
  multi-case piecewise formula subtly wrong), the code samples (b, p)
  directly with bounded uniform priors and a hard cutoff at b = 1+p. This
  covers the exact same physically-valid region (including grazing orbits)
  as the paper's method, just with a little less sampling efficiency near
  the boundary. If you have the literal closed-form version, swap it into
  `log_prior()` in `bayesian_fit.py` -- see the module docstring, or the
  `juliet` package, for the exact equations.

If you do have a working PyMC3/exoplanet/starry environment and want the
as-specified version, `log_prior`/`log_likelihood` in `bayesian_fit.py`
translate directly -- swap the forward model call for `starry`'s and the
sampler for `pm.sample`.

## Environment notes (read before `pip install`)

`triceratops` (the FPP/NFPP validation package) is the trickiest
dependency here, for two unrelated reasons that both needed pinning:

1. It depends on `pytransit`, and its published pin (`pytransit==2.2`)
   imports the long-removed `numpy.int` alias, which breaks on any modern
   numpy (>=1.24). `requirements.txt` pins `pytransit==2.7.1` instead,
   which fixes this and was verified to work with triceratops in a clean
   install.
2. Both `pytransit` and `triceratops` still use the deprecated
   `pkg_resources` module, which recent `setuptools` releases (80+) removed
   entirely. `requirements.txt` pins `setuptools<81` to keep it available.

This exact combination (`pip install -r requirements.txt` as shipped) was
verified end-to-end in a clean virtual environment: every package in the
list imports correctly together, including `triceratops`, on Python 3.12
with numpy 2.x. If you hit a resolver conflict anyway, install in this
order: `pip install -r requirements.txt` as one command (not one package at
a time) -- pip's resolver needs to see the `pytransit==2.7.1` and
`setuptools<81` constraints at the same time as `triceratops` to pick a
compatible `triceratops` build automatically.

## What needs internet access, and what doesn't

| Needs internet | Fully offline |
|---|---|
| `download_light_curve()` (MAST) | `simulate_light_curve()` and everything built on it |
| `validation.compute_fpp_nfpp()` (real triceratops: Gaia/TIC/TRILEGAL) | `validation.compute_fpp_nfpp_fallback()` (rough heuristic, clearly labeled as such -- not a substitute for a real result) |
| `--target` / `--validate` flags in `run_pipeline.py` | `--synthetic` flag in `run_pipeline.py` |

Everything was developed and smoke-tested in a sandboxed environment with
no access to MAST/Gaia, using the synthetic generator and the offline FPP
fallback -- so the offline path is solid. The real-data paths (download +
triceratops) are written against the verified, real package APIs but
haven't been exercised against live MAST/Gaia from this environment; try
them first on a single target before trusting a full run.

## Your dataset question: is Kepler + TESS combined good for training?

Short answer: yes, with one specific caveat that this project's
architecture already addresses.

Combining them is well precedented -- e.g. the published "ExoNet" approach
trains on the Kepler KOI catalog and tests on TESS TOIs, and the TESS
"Triple-9" (TT9) catalog was explicitly built as a uniformly-vetted ML
training set in the TESS era. Concretely, the obvious places to source
labels:

* **Kepler**: the NASA Exoplanet Archive's **Cumulative KOI table**.
  Use `koi_disposition` / `koi_pdisposition` as your label, `kepid` as the
  GroupKFold group.
* **TESS**: the **TOI catalog** + **ExoFOP-TESS** dispositions. Use the
  TFOPWG disposition (CP/PC/FP/FA/KP) as your label, `tic_id` as the group.

The caveat: Kepler and TESS differ in cadence, pixel scale (TESS's 21
arcsec/pixel vs. Kepler's ~4 arcsec/pixel) and noise characteristics, so a
model trained on **raw flux arrays** from one mission can struggle on the
other -- that domain-shift problem is exactly why this project uses
engineered scalar features for the Random Forest instead of the spec's raw
CNN arrays (see "Why Random Forest" above); scalar diagnostics like
flat-bottom fraction or centroid-shift significance mean roughly the same
thing regardless of which telescope produced them. Two things worth doing
when you get to real training, both already supported by this codebase:

1. The `is_tess` feature in `feature_extraction.py` lets the Random Forest
   learn mission-specific quirks explicitly rather than being blind to
   them.
2. Validate with a mission-stratified split in addition to GroupKFold --
   e.g. train on Kepler + most of TESS, hold out a chunk of TESS-only stars,
   and check accuracy doesn't collapse on the held-out mission. If it does,
   that's a sign some feature is leaking mission identity in an unhelpful
   way (e.g. noise floor) rather than learning real transit physics.

## Full dependency list (check you have these)

```
numpy, scipy, pandas, matplotlib, astropy          # core scientific stack
scikit-learn, joblib                                 # Random Forest + model persistence
pyyaml, tqdm                                          # config + progress bars
lightkurve, wotan, transitleastsquares               # acquisition, detrending, detection
batman-package, emcee, corner                        # Bayesian fit (forward model + MCMC + corner plots)
setuptools<81, pytransit==2.7.1, triceratops          # statistical validation (FPP/NFPP) -- see Environment notes
pytest                                                # only needed to run tests/
```

All of the above were verified to install together cleanly and import
without errors in a fresh Python 3.12 virtual environment (numpy 2.4.x,
scikit-learn 1.9.x, lightkurve 2.6.x).

## Project layout

```
exoplanet-pipeline/
|-- config.yaml                  # every threshold/setting in one place
|-- requirements.txt
|-- run_pipeline.py              # CLI entry point
|-- src/
|   |-- data_acquisition.py      # stage 1
|   |-- detrending.py            # stage 2
|   |-- detection.py             # stage 3
|   |-- feature_extraction.py    # stage 4
|   |-- classification.py        # stage 5 (Random Forest + taxonomy)
|   |-- bayesian_fit.py          # stage 6
|   |-- validation.py            # stage 7
|   |-- visualize.py             # stage 8
|   |-- pipeline.py              # orchestrates 1-8
|-- scripts/
|   |-- generate_training_set.py # builds a labeled synthetic dataset
|   |-- train_random_forest.py   # trains + saves the classifier
|-- tests/
|   |-- test_pipeline_synthetic.py
|-- data/        (synthetic_training_set.csv goes here once generated)
|-- models/      (rf_classifier.joblib / feature_scaler.joblib go here once trained)
|-- outputs/      (diagnostic plots land here; example_diagnostic_plot.png included)
```

## Known limitations (read before trusting results)

* The synthetic data generator (`simulate_light_curve`) is a bootstrap
  *teaching* dataset for exercising the pipeline end-to-end, not a
  substitute for real labeled TCEs -- swap in the Kepler/TESS catalogs
  above before drawing any real conclusions from the classifier.
* TLS settings in `config.yaml` favor real-target accuracy (one real
  target takes well under two minutes). `scripts/generate_training_set.py`
  uses faster, coarser TLS settings to make bulk synthetic-data generation
  tractable -- don't reuse those fast settings for analyzing a real target.
* `validation.compute_fpp_nfpp_fallback()` is a rough monotonic stand-in,
  not a real probability estimate. Treat any FPP/NFPP number as provisional
  until you've run the real `triceratops` path with internet access.
