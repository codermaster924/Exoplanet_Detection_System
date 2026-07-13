"""
run_pipeline.py
-----------------
Top-level entry point. Two modes:

  Offline / no internet needed (great for testing the install):
    python run_pipeline.py --synthetic PLANET_CANDIDATE
    python run_pipeline.py --synthetic BACKGROUND_BLEND --seed 7

  Real data (needs internet access to MAST; add --validate for triceratops,
  which also needs internet access to Gaia/TIC/TRILEGAL):
    python run_pipeline.py --target "TIC 261136679" --mission TESS
    python run_pipeline.py --target "TIC 261136679" --mission TESS --validate

Either way, results print to the console and a diagnostic PNG is written
to outputs/.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import data_acquisition as acq
import classification as clf
import pipeline as pipe


def main():
    parser = argparse.ArgumentParser(description="AI-enabled exoplanet detection/classification pipeline")
    parser.add_argument("--target", type=str, default=None, help='e.g. "TIC 261136679" or "KIC 11442793"')
    parser.add_argument("--mission", type=str, default="TESS", choices=["TESS", "Kepler"])
    parser.add_argument("--synthetic", type=str, default=None,
                         choices=clf.CLASSES, help="Generate a synthetic light curve of this class instead")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--validate", action="store_true",
                         help="Run the real triceratops FPP/NFPP validation (needs internet)")
    parser.add_argument("--no-bayesian", action="store_true", help="Skip the emcee fit (much faster)")
    # NEW: optional stellar parameters for physical derived quantities
    parser.add_argument("--rs-solar", type=float, default=None,
                        help="Stellar radius in solar radii (enables Rp in Earth/Jupiter radii and a in AU)")
    parser.add_argument("--t-star", type=float, default=None,
                        help="Stellar effective temperature in K (enables equilibrium temperature estimate)")
    args = parser.parse_args()

    if not args.target and not args.synthetic:
        parser.error("Pass either --target (real data) or --synthetic CLASS_NAME (offline test).")

    config = pipe.load_config()

    model, scaler = None, None
    model_path = os.path.join(os.path.dirname(__file__), config["classification"]["model_path"])
    scaler_path = os.path.join(os.path.dirname(__file__), config["classification"]["scaler_path"])
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model, scaler = clf.load_model(model_path, scaler_path)
        print(f"Loaded trained classifier from {model_path}")
    else:
        print(
            "No trained model found at models/rf_classifier.joblib -- "
            "run scripts/generate_training_set.py then scripts/train_random_forest.py first. "
            "Continuing with classification disabled (will report PLANET_CANDIDATE by default)."
        )

    if args.synthetic:
        print(f"Simulating a synthetic '{args.synthetic}' light curve (seed={args.seed}) ...")
        lc_data = acq.simulate_light_curve(label=args.synthetic, seed=args.seed)
    else:
        print(f"Downloading {args.target} from MAST (mission={args.mission}) -- requires internet ...")
        lc_data = acq.download_light_curve(args.target, mission=args.mission)

    result = pipe.run_pipeline(
        lc_data, config, model=model, scaler=scaler,
        run_bayesian=not args.no_bayesian, run_validation=args.validate,
    )

    print("\n" + "=" * 70)
    if not result["is_tce"]:
        print(result["message"])
        # [NEW] Single-transit results printed even when no periodic TCE found
        st = result.get("single_transit")
        if st is not None:
            print(f"\nSingle-Transit Search:  {st.tier}  "
                  f"(confidence={st.confidence_score:.0f}/100, "
                  f"SNR={st.best_snr:.1f}, depth={st.best_depth_ppm:.0f} ppm)")
            print(f"Recommendation:  {st.recommendation}")
            if "plot_path" in result:
                print(f"Diagnostic plot:   {result['plot_path']}")
    else:
        tce = result["tce"]
        print(f"Target:            {result['target_id']}")
        print(f"Period:            {tce.period:.5f} days")
        print(f"Duration:          {tce.duration * 24:.2f} hours")
        print(f"Depth:             {tce.depth * 1e6:.1f} ppm")
        print(f"SDE / MES:         {tce.sde:.2f} / {tce.mes:.2f}")

        # ----------------------------------------------------------------
        # CHANGED: confidence calibration display
        # Old code printed the raw prob dict which is hard to read:
        #   Classification: PLANET_CANDIDATE ({'BACKGROUND_BLEND': 0.0, ...})
        # New code shows the top probability, tier, and reasons.
        # ----------------------------------------------------------------
        predicted  = result["predicted_class"]
        probs      = result["class_probabilities"]
        top_prob   = probs.get(predicted, 0.0) if isinstance(probs, dict) else 0.0

        # Build confidence report from the stored feature dict if available,
        # otherwise pass an empty dict (tier will still be computed from probs).
        feature_dict = result.get("feature_dict", {})
        confidence = clf.calibrate_confidence(predicted, probs, feature_dict)

        print(f"Classification:    {predicted}  ({top_prob:.0%})")
        print(f"Confidence:        {confidence.tier}  "
              f"[top={confidence.top_probability:.0%}, "
              f"margin={confidence.margin:.0%} over {confidence.runner_up_class}]")
        if confidence.reasons:
            print("Confidence notes:")
            for reason in confidence.reasons:
                print(f"  - {reason}")

        print(f"Refined source:    {result['fine_grained_label']}")

        # ----------------------------------------------------------------
        # CHANGED: uncertainty report display
        # Old code only showed a single Rp/Rs line in asymmetric ± form.
        # New code prints the full UncertaintyReport including derived
        # physical quantities when rs_solar / t_star_k were supplied.
        # ----------------------------------------------------------------
        if "bayesian_fit" in result:
            bay = result["bayesian_fit"]

            # If the BayesianFitResult already carries an uncertainty_report
            # (i.e., run_pipeline passed rs_solar / t_star_k through), use it.
            # Otherwise re-build it from the raw percentiles so the output is
            # always clean regardless of whether stellar params were given.
            if hasattr(bay, "uncertainty_report") and bay.uncertainty_report is not None:
                print("\n" + bay.uncertainty_report.pretty(decimals=4))
            else:
                # Fallback: run derive + build manually with CLI stellar args
                from bayesian_fit import (
                    _derive_physical_quantities, build_uncertainty_report, PARAM_NAMES
                )
                derived = _derive_physical_quantities(
                    bay.samples, PARAM_NAMES,
                    rs_solar=args.rs_solar,
                    t_star_k=args.t_star,
                )
                report = build_uncertainty_report(bay.percentiles, derived)
                print("\n" + report.pretty(decimals=4))

        v = result["validation"]
        fallback_note = (
            " [offline fallback estimate -- not a real triceratops run]"
            if result.get("validation_is_fallback") else ""
        )
        print(f"\nFPP / NFPP:        {v.fpp*100:.2f}% / {v.nfpp*100:.2f}%  ->  {v.status}{fallback_note}")

        # [NEW] Single-transit summary alongside the periodic detection
        st = result.get("single_transit")
        if st is not None:
            print(f"\nSingle-Transit Search:  {st.tier}  "
                  f"(confidence={st.confidence_score:.0f}/100, "
                  f"SNR={st.best_snr:.1f}, depth={st.best_depth_ppm:.0f} ppm)")
            print(f"Recommendation:  {st.recommendation}")

        print(f"Diagnostic plot:   {result['plot_path']}")
    print("=" * 70)


if __name__ == "__main__":
    main()