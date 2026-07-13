"""
run_pipeline_dual.py
-----------------------
Runs the pipeline once (data acquisition -> detrend -> TLS -> features),
then classifies the SAME signal with BOTH trained models and prints both
verdicts side by side:

  1. The SYNTHETIC model (models/rf_classifier_synthetic.joblib) -- your
     full 6-class taxonomy (PLANET_CANDIDATE, ECLIPSING_BINARY_ONTARGET,
     BACKGROUND_BLEND, STELLAR_VARIABILITY, INSTRUMENTAL_FALSE_POSITIVE,
     OTHER_UNKNOWN).
  2. The REAL-DATA model (models/rf_classifier_real.joblib) -- trained on
     actual TESS TOI dispositions, only PLANET_CANDIDATE vs
     FALSE_POSITIVE_GENERIC (see generate_real_training_set.py for why).

The Bayesian fit, validation (FPP/NFPP) and diagnostic plot are generated
once, using the synthetic model's prediction for the fine-grained label
(since only that model has one) -- the real-data model's verdict is shown
as an extra cross-check line in the printed report and on the plot is not
duplicated to keep the figure readable.

USAGE
    python run_pipeline_dual.py --synthetic PLANET_CANDIDATE --seed 5 --no-bayesian
    python run_pipeline_dual.py --target "TIC 261136679" --mission TESS
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import data_acquisition as acq
import detrending as det
import detection as dtc
import feature_extraction as feat
import classification as clf
import bayesian_fit as bayes
import validation as val
import visualize as viz
import pipeline as pipe


def load_dual_models(models_dir: str):
    synth_path = (os.path.join(models_dir, "rf_classifier_synthetic.joblib"),
                  os.path.join(models_dir, "feature_scaler_synthetic.joblib"))
    real_path = (os.path.join(models_dir, "rf_classifier_real.joblib"),
                 os.path.join(models_dir, "feature_scaler_real.joblib"))

    synth_model = synth_scaler = real_model = real_scaler = None

    if os.path.exists(synth_path[0]) and os.path.exists(synth_path[1]):
        synth_model, synth_scaler = clf.load_model(*synth_path)
        print(f"Loaded synthetic 6-class model from {synth_path[0]}")
    else:
        print(f"WARNING: synthetic model not found at {synth_path[0]} -- "
              "run the synthetic training steps first (see README / earlier instructions).")

    if os.path.exists(real_path[0]) and os.path.exists(real_path[1]):
        real_model, real_scaler = clf.load_model(*real_path)
        print(f"Loaded real-data 2-class model from {real_path[0]}")
    else:
        print(f"WARNING: real-data model not found at {real_path[0]} -- "
              "run scripts/generate_real_training_set.py + train_random_forest.py first.")

    return (synth_model, synth_scaler), (real_model, real_scaler)


def main():
    parser = argparse.ArgumentParser(description="Classify one target with BOTH the synthetic and real-data models")
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--mission", type=str, default="TESS", choices=["TESS", "Kepler"])
    parser.add_argument("--synthetic", type=str, default=None, choices=clf.CLASSES)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-bayesian", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if not args.target and not args.synthetic:
        parser.error("Pass either --target (real data) or --synthetic CLASS_NAME (offline test).")

    config = pipe.load_config()
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    (synth_model, synth_scaler), (real_model, real_scaler) = load_dual_models(models_dir)

    if args.synthetic:
        print(f"Simulating a synthetic '{args.synthetic}' light curve (seed={args.seed}) ...")
        lc_data = acq.simulate_light_curve(label=args.synthetic, seed=args.seed)
    else:
        print(f"Downloading {args.target} from MAST (mission={args.mission}) ...")
        lc_data = acq.download_light_curve(args.target, mission=args.mission)

    raw_flux = lc_data.flux.copy()
    seed_duration = det.estimate_duration_grid_seed(
        period_days=3.0, stellar_radius_rsun=lc_data.stellar_params.get("radius", 1.0) or 1.0
    )
    flatten_flux, trend_flux = det.detrend_light_curve(
        lc_data.time, lc_data.flux, expected_transit_duration_days=seed_duration,
        method=config["detrending"]["method"],
        window_multiple=config["detrending"]["window_multiple_of_duration"],
        break_tolerance_days=config["detrending"]["break_tolerance_days"],
    )

    tce = dtc.run_tls_search(
        lc_data.time, flatten_flux,
        period_min_days=config["detection"]["period_min_days"],
        period_max_days=config["detection"]["period_max_days"],
        sde_threshold=config["detection"]["sde_threshold"],
        mes_threshold=config["detection"]["mes_threshold"],
        oversampling_factor=config["detection"]["oversampling_factor"],
        duration_grid_step=config["detection"]["duration_grid_step"],
        stellar_radius_rsun=lc_data.stellar_params.get("radius"),
    )

    print("\n" + "=" * 70)
    if not tce.is_tce:
        print(f"No significant periodic signal found (SDE={tce.sde:.2f}, MES={tce.mes:.2f}). "
              "Nothing to classify or validate.")
        print("=" * 70)
        return

    features = feat.extract_features(
        lc_data.time, flatten_flux, tce,
        centroid_col=lc_data.centroid_col, centroid_row=lc_data.centroid_row,
        stellar_params=lc_data.stellar_params, mission=lc_data.mission,
        global_view_bins=config["features"]["global_view_bins"],
        local_view_bins=config["features"]["local_view_bins"],
        local_view_half_width_in_durations=config["features"]["local_view_half_width_in_durations"],
    )

    # --- classify with BOTH models on the exact same extracted features ---
    if synth_model is not None:
        synth_pred, synth_probs = clf.predict(synth_model, synth_scaler, features)
        synth_fine_label = clf.refine_v_shape_subclass(features, synth_pred)
    else:
        synth_pred, synth_probs, synth_fine_label = "UNAVAILABLE", {}, "UNAVAILABLE"

    if real_model is not None:
        real_pred, real_probs = clf.predict(real_model, real_scaler, features)
    else:
        real_pred, real_probs = "UNAVAILABLE", {}

    print(f"Target:                  {lc_data.target_id}")
    print(f"Period / Duration / Depth: {tce.period:.5f} d  /  {tce.duration*24:.2f} hr  /  {tce.depth*1e6:.1f} ppm")
    print(f"SDE / MES:                {tce.sde:.2f} / {tce.mes:.2f}")
    print("-" * 70)
    print(f"[Synthetic 6-class model] -> {synth_pred}   (p={synth_probs.get(synth_pred, 0):.2f})")
    print(f"                              refined source: {synth_fine_label}")
    print(f"[Real-data 2-class model] -> {real_pred}   (p={real_probs.get(real_pred, 0):.2f})")
    if synth_pred != "UNAVAILABLE" and real_pred != "UNAVAILABLE":
        agree = (synth_pred == "PLANET_CANDIDATE") == (real_pred == "PLANET_CANDIDATE")
        print(f"                              agreement with synthetic model: {'YES' if agree else 'NO -- worth a closer look'}")
    print("-" * 70)

    # --- Bayesian fit + validation + plot (uses synthetic model's label) ---
    bayes_result = None
    if not args.no_bayesian:
        bayes_result = bayes.run_bayesian_fit(
            lc_data.time, flatten_flux, lc_data.flux_err,
            period_guess=tce.period, t0_guess=tce.t0,
            rp_rs_guess=max(0.01, tce.depth ** 0.5), impact_param_guess=0.3,
            n_walkers=config["bayesian_fit"]["walkers"],
            burn_in_steps=config["bayesian_fit"]["burn_in_steps"],
            production_steps=config["bayesian_fit"]["production_steps"],
            rp_rs_min=config["bayesian_fit"]["radius_ratio_min"],
            rp_rs_max=config["bayesian_fit"]["radius_ratio_max"],
        )
        p16, p50, p84 = bayes_result.percentiles["rp_rs"]
        print(f"Posterior Rp/Rs:          {p50:.4f}  (+{p84-p50:.4f} / -{p50-p16:.4f})")

    validation_result = None
    if args.validate:
        try:
            tic_numeric = int("".join(ch for ch in lc_data.target_id if ch.isdigit()) or "0")
            validation_result = val.compute_fpp_nfpp(
                tic_numeric, lc_data.sectors or [1], lc_data.time, flatten_flux,
                float(lc_data.flux_err.mean()), tce.period, config["validation"],
            )
        except Exception as e:
            print(f"Real triceratops validation failed ({e}) -- using offline fallback instead.")
    if validation_result is None:
        validation_result = val.compute_fpp_nfpp_fallback(
            synth_probs if synth_probs else {"PLANET_CANDIDATE": real_probs.get("PLANET_CANDIDATE", 0.5)},
            features["centroid_shift_significance"], features["odd_even_depth_diff_sigma"],
            config["validation"],
        )
        print("(FPP/NFPP below is an offline fallback estimate, not a real triceratops run)")
    print(f"FPP / NFPP:               {validation_result.fpp*100:.2f}% / {validation_result.nfpp*100:.2f}%  "
          f"->  {validation_result.status}")

    save_path = os.path.join(config["paths"]["outputs_dir"], f"{lc_data.target_id.replace(' ', '_')}_dual_diagnostic.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    viz.plot_diagnostic(
        lc_data, raw_flux, trend_flux, flatten_flux, tce,
        synth_pred if synth_pred != "UNAVAILABLE" else real_pred,
        synth_probs if synth_probs else real_probs,
        synth_fine_label,
        bayes_result=bayes_result, validation_result=validation_result,
        save_path=save_path,
    )
    print(f"Diagnostic plot:          {save_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
