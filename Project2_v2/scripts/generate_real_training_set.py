"""
generate_real_training_set.py
--------------------------------
Builds a labeled training set from REAL TESS data, using the public TOI
(TESS Objects of Interest) catalog from ExoFOP as the source of labels, and
downloading the actual light curve for each one from MAST via lightkurve.

IMPORTANT, READ FIRST -- what labels you actually get:
The TOI catalog's "TFOPWG Disposition" column distinguishes:
    CP = Confirmed Planet, KP = Known Planet, PC = Planet Candidate
    FP = False Positive, FA = False Alarm
It does NOT say *what kind* of false positive (eclipsing binary vs.
background blend vs. instrumental vs. starspot, etc.) -- that fine-grained
breakdown simply isn't in this public catalog. So this script only produces
TWO usable classes from real data:
    PLANET_CANDIDATE        (CP, KP, PC)
    FALSE_POSITIVE_GENERIC  (FP, FA)
This is honest and deliberate -- training a 6-class model on real labels
that don't actually exist would just be guessing. If you want the full
6-class breakdown (which the rest of this codebase is built around), use
`generate_training_set.py` (synthetic data) instead, or come back to this
script later once you've cross-matched against a catalog that DOES have
false-positive subtypes (e.g. the Kepler "Robovetter" flags, which TESS
doesn't have a public equivalent of yet).

HOW TO GET THE TOI CSV
1. Go to https://exofop.ipac.caltech.edu/tess/view_toi.php
2. Click "Download Table" (top of the page) -> choose CSV.
3. Upload that CSV into the same folder as this script is run from (in
   Colab: use files.upload(); locally: just drop it into the project
   folder), and pass its path with --toi-csv.

WHAT THIS SCRIPT DOES
For each row in the TOI table (up to --max-rows), it:
  1. Looks up the TIC ID and downloads the light curve from MAST (PDCSAP
     flux, hard quality bitmask) via lightkurve -- needs internet access.
  2. Detrends it (wotan biweight) and runs a TLS search to confirm/refine
     the period (TOI catalog already gives an approximate period/epoch/
     duration, which TLS search is narrowed around for speed and reliability).
  3. Extracts the same feature set used everywhere else in this project
     (feature_extraction.py), so the output is a drop-in replacement for
     synthetic_training_set.csv.
  4. Appends one row with that target's TIC ID as `star_id` (so GroupKFold
     in train_random_forest.py still works correctly) and the collapsed
     PLANET_CANDIDATE / FALSE_POSITIVE_GENERIC label.

THIS WILL BE SLOW. Downloading + detrending + TLS-searching a real target
typically takes 30 seconds to a few minutes depending on how many sectors
it has and your internet speed. Use --max-rows to start small (e.g. 20-30)
and confirm it works end-to-end before doing a big run. Individual targets
that fail to download or fail TLS are skipped with a printed warning --
this is normal for real data (not every TIC ID has public 2-min data,
some downloads time out, etc.) and the script keeps going.

USAGE
    python scripts/generate_real_training_set.py --toi-csv toi.csv --max-rows 30
    python scripts/generate_real_training_set.py --toi-csv toi.csv --max-rows 500 --output data/real_training_set.csv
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

warnings.filterwarnings("ignore")

# TOI catalog dispositions -> the two labels we can honestly support from
# this catalog alone (see module docstring for why it's only two classes).
PLANET_DISPOSITIONS = {"CP", "KP", "PC", "APC"}   # APC = "ambiguous planet candidate"
FALSE_POSITIVE_DISPOSITIONS = {"FP", "FA"}


def find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """ExoFOP CSV column names have varied slightly across export versions;
    find whichever of these is actually present."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} found in CSV columns: {list(df.columns)}")


def process_one_toi(tic_id, period_guess, t0_guess, duration_guess_hours, disposition) -> dict | None:
    """Download + detrend + TLS-search + extract features for one TIC ID.
    Returns None (and prints a warning) if anything in the chain fails --
    that's expected occasionally with real data, not a bug to chase."""
    try:
        lc = acq.download_light_curve(f"TIC {int(tic_id)}", mission="TESS", author="SPOC", cadence="short")
    except Exception as e:
        print(f"  [skip] TIC {tic_id}: download failed ({e})")
        return None

    if len(lc) < 500:
        print(f"  [skip] TIC {tic_id}: light curve too short ({len(lc)} points)")
        return None

    try:
        duration_days = max(0.02, float(duration_guess_hours) / 24.0) if duration_guess_hours else \
            det.estimate_duration_grid_seed(period_days=float(period_guess) if period_guess else 5.0)
        flat, _ = det.detrend_light_curve(lc.time, lc.flux, expected_transit_duration_days=duration_days)
    except Exception as e:
        print(f"  [skip] TIC {tic_id}: detrending failed ({e})")
        return None

    try:
        # Narrow the TLS search around the TOI's known approximate period
        # when we have one -- much faster and more reliable than a blind
        # search, and still lets TLS refine/confirm the exact value.
        if period_guess and period_guess > 0:
            period_min = max(0.3, period_guess * 0.9)
            period_max = period_guess * 1.1
        else:
            period_min, period_max = 0.5, 20.0

        tce = dtc.run_tls_search(
            lc.time, flat, period_min_days=period_min, period_max_days=period_max,
            sde_threshold=0.0, mes_threshold=0.0,  # keep every row regardless of significance
        )
    except Exception as e:
        print(f"  [skip] TIC {tic_id}: TLS search failed ({e})")
        return None

    try:
        features = feat.extract_features(
            lc.time, flat, tce,
            centroid_col=lc.centroid_col, centroid_row=lc.centroid_row,
            stellar_params=lc.stellar_params, mission=lc.mission,
        )
    except Exception as e:
        print(f"  [skip] TIC {tic_id}: feature extraction failed ({e})")
        return None

    if disposition in PLANET_DISPOSITIONS:
        label = "PLANET_CANDIDATE"
    elif disposition in FALSE_POSITIVE_DISPOSITIONS:
        label = "FALSE_POSITIVE_GENERIC"
    else:
        print(f"  [skip] TIC {tic_id}: unrecognized disposition '{disposition}'")
        return None

    features["star_id"] = f"TIC_{int(tic_id)}"
    features["label"] = label
    features["toi_disposition"] = disposition
    return features


def main():
    parser = argparse.ArgumentParser(description="Build a real-data training set from the TESS TOI catalog")
    parser.add_argument("--toi-csv", type=str, required=True, help="Path to the TOI CSV downloaded from ExoFOP")
    parser.add_argument("--max-rows", type=int, default=30, help="Max number of TOIs to process (start small!)")
    parser.add_argument("--output", type=str, default=os.path.join(
        os.path.dirname(__file__), "..", "data", "real_training_set.csv"))
    parser.add_argument("--shuffle", action="store_true",
                         help="Shuffle rows before truncating to --max-rows, for a more representative sample")
    args = parser.parse_args()

    df = pd.read_csv(args.toi_csv, comment="#")
    print(f"Loaded TOI catalog: {len(df)} rows, columns: {list(df.columns)[:10]}...")

    tic_col = find_column(df, ["TIC ID", "TIC", "tid"])
    disp_col = find_column(df, ["TFOPWG Disposition", "TFOPWG_disposition", "tfopwg_disp"])
    period_col = find_column(df, ["Period (days)", "Period", "pl_orbper"])
    epoch_col = find_column(df, ["Epoch (BJD)", "Epoch", "pl_tranmid"])
    duration_col = find_column(df, ["Duration (hours)", "Duration", "pl_trandurh"])

    df = df[df[disp_col].isin(PLANET_DISPOSITIONS | FALSE_POSITIVE_DISPOSITIONS)].copy()
    print(f"After filtering to usable dispositions: {len(df)} rows")
    print(df[disp_col].value_counts())

    if args.shuffle:
        df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    df = df.head(args.max_rows)

    rows = []
    t_start = time.time()
    for i, row in df.iterrows():
        tic_id = row[tic_col]
        print(f"[{len(rows)+1}/{len(df)}] TIC {tic_id} (disposition={row[disp_col]}) "
              f"-- {time.time()-t_start:.0f}s elapsed")
        result = process_one_toi(
            tic_id,
            period_guess=row.get(period_col),
            t0_guess=row.get(epoch_col),
            duration_guess_hours=row.get(duration_col),
            disposition=row[disp_col],
        )
        if result is not None:
            rows.append(result)

    if not rows:
        print("\nNo rows were successfully processed -- nothing to save. "
              "Check your internet connection and the CSV column names printed above.")
        return

    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"\nSaved {len(out_df)} rows to {args.output}")
    print(out_df["label"].value_counts())
    print(f"\nTotal time: {(time.time()-t_start)/60:.1f} minutes")


if __name__ == "__main__":
    main()
