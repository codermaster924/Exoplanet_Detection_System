"""
generate_training_set.py
--------------------------
Builds a labeled, feature-extracted training set for the Random Forest by
running the synthetic light curve generator through detrending + TLS +
feature extraction, exactly the same code path real data goes through.

IMPORTANT: this is a bootstrap/teaching dataset, not a substitute for real
labeled TCEs. Once you're ready to train on the real thing, point this same
feature-extraction pipeline at:
  * Kepler: the NASA Exoplanet Archive Cumulative KOI table
    (https://exoplanetarchive.ipac.caltech.edu) -- use `koi_disposition` /
    `koi_pdisposition` as labels, `kepid` as the GroupKFold group.
  * TESS: the TOI catalog + ExoFOP-TESS dispositions
    (https://exofop.ipac.caltech.edu/tess) -- use the TFOPWG disposition
    (CP/PC/FP/FA/KP) as labels, `tic_id` as the GroupKFold group.
See the README for the full discussion of why combining the two needs care.

Each synthetic "star" gets 1-3 repeated observations (think: multiple TESS
sectors of the same target) sharing one `star_id`, specifically so the
GroupKFold split in train_random_forest.py has something real to do --
with only one row per star, GroupKFold degenerates into plain KFold.

RUNTIME: detrending (~7s) + a TLS search (~8-70s depending on settings) per
sample dominates the cost. Default settings here trade some TLS sensitivity
for speed since this is bootstrap training data, not a final science result
-- full default-accuracy TLS settings (used elsewhere in the pipeline for
analyzing one real target) would take ~70s/sample, i.e. many hours for a
few hundred samples. Use --smoke-test first to confirm everything works
before committing to a full run.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import data_acquisition as acq
import detrending as det
import detection as dtc
import feature_extraction as feat
import classification as clf

warnings.filterwarnings("ignore")

OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_training_set.csv")

# Faster-than-default TLS settings, used only for bootstrapping training
# labels (real single-target analysis in run_pipeline.py uses the full
# settings from config.yaml instead).
FAST_TLS_KWARGS = dict(period_min_days=0.5, period_max_days=15.0,
                        sde_threshold=0.0, mes_threshold=0.0,  # we want every row, regardless of significance
                        oversampling_factor=1, duration_grid_step=1.4)


def build_one_row(label: str, star_id: str, seed: int) -> dict:
    lc = acq.simulate_light_curve(label=label, seed=seed)

    seed_duration = det.estimate_duration_grid_seed(period_days=3.0)
    flatten_flux, _ = det.detrend_light_curve(
        lc.time, lc.flux, expected_transit_duration_days=seed_duration
    )

    tce = dtc.run_tls_search(lc.time, flatten_flux, **FAST_TLS_KWARGS)

    features = feat.extract_features(
        lc.time, flatten_flux, tce,
        centroid_col=lc.centroid_col, centroid_row=lc.centroid_row,
        stellar_params=lc.stellar_params, mission=lc.mission,
    )
    features["star_id"] = star_id
    features["label"] = label
    features["sde_at_detection"] = tce.sde
    return features


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic labeled training set")
    parser.add_argument("--n-stars", type=int, default=40, help="Stars per class (default: 40)")
    parser.add_argument("--smoke-test", action="store_true",
                         help="Tiny run (3 stars/class, 1 repeat) to verify everything works")
    args = parser.parse_args()

    n_stars_per_class = 3 if args.smoke_test else args.n_stars
    repeats_range = (1, 1) if args.smoke_test else (1, 3)

    rng = np.random.default_rng(0)
    rows = []
    seed_counter = 0
    t_start = time.time()

    for label in clf.CLASSES:
        for star_idx in range(n_stars_per_class):
            star_id = f"{label}_STAR_{star_idx:04d}"
            n_repeats = rng.integers(repeats_range[0], repeats_range[1] + 1)
            for _ in range(n_repeats):
                seed_counter += 1
                try:
                    row = build_one_row(label, star_id, seed=seed_counter)
                    rows.append(row)
                except Exception as e:
                    print(f"  [skip] {label} star {star_idx} seed {seed_counter}: {e}")

        elapsed = time.time() - t_start
        print(f"Generated class {label}: running total {len(rows)} rows ({elapsed:.0f}s elapsed)")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows ({df['star_id'].nunique()} unique stars) to {OUTPUT_CSV}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
