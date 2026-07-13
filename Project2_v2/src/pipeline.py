"""
pipeline.py
------------
Orchestrates every stage end-to-end:

  data_acquisition -> detrending -> detection (TLS/TCE) -> feature_extraction
  -> classification (Random Forest) -> refine_v_shape_subclass
  -> bayesian_fit (emcee) -> validation (triceratops, with offline fallback)
  -> visualize (multi-panel diagnostic plot)

Use `run_pipeline_on_synthetic(...)` while developing offline, and
`run_pipeline(target_id=...)` once you're ready to point it at a real
TIC/KIC id (requires internet access to MAST/Gaia).
"""

from __future__ import annotations

import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(__file__))

import data_acquisition as acq
import detrending as det
import detection as dtc
import feature_extraction as feat
import classification as clf
import bayesian_fit as bayes
import validation as val
import visualize as viz


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _plot_single_transit_only(lc_data, raw_flux, trend_flux, flatten_flux,
                               st_result, save_path: str):
    """
    [NEW] Minimal diagnostic plot used when TLS finds no periodic signal but
    the single-transit scanner found a candidate.  Shows the full light curve
    plus a zoomed single-transit panel.
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(13, 8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1.3], hspace=0.50, wspace=0.3)

    time = lc_data.time

    # Full light curve with transit marker
    ax_full = fig.add_subplot(gs[0, :])
    ax_full.plot(time, raw_flux, ".", ms=2, color="#7f8c8d", alpha=0.5, label="Raw flux")
    ax_full.plot(time, trend_flux, "-", lw=1.5, color="#e74c3c", label="Biweight trend")
    if st_result.found:
        ax_full.axvline(st_result.best_t0, color="#e67e22", lw=2.0, ls="--",
                        label=f"Single transit (t0={st_result.best_t0:.3f} d)")
    ax_full.set_xlabel("Time [days]")
    ax_full.set_ylabel("Normalized flux")
    ax_full.set_title(
        f"{lc_data.target_id}  ({lc_data.mission})  -- No periodic TCE  |  "
        f"Single-transit: {st_result.tier}"
    )
    ax_full.legend(loc="upper right", fontsize=8)

    # Zoomed single-transit
    ax_zoom = fig.add_subplot(gs[1, 0])
    half_win = (st_result.best_duration_hrs / 24.0) * 3.0
    mask = (time >= st_result.best_t0 - half_win) & (time <= st_result.best_t0 + half_win)
    if mask.sum() > 3:
        t_rel = (time[mask] - st_result.best_t0) * 24.0
        ax_zoom.plot(t_rel, flatten_flux[mask], ".", ms=5, color="#2c3e50", alpha=0.7)
        ax_zoom.axvspan(-st_result.best_duration_hrs / 2, st_result.best_duration_hrs / 2,
                        color="#e67e22", alpha=0.18, label="Transit window")
        ax_zoom.axvline(0, color="#e67e22", lw=1.5, ls="--")
        ax_zoom.axhline(1.0, color="gray", lw=0.8, ls=":")
        ax_zoom.set_xlabel("Hours from mid-point")
        ax_zoom.set_ylabel("Normalized flux")
        ax_zoom.set_title(
            f"Zoom  SNR={st_result.best_snr:.1f}  depth={st_result.best_depth_ppm:.0f} ppm  "
            f"conf={st_result.confidence_score:.0f}/100", fontsize=9
        )
        ax_zoom.legend(fontsize=7)

    # Recommendation text
    ax_txt = fig.add_subplot(gs[1, 1])
    ax_txt.set_axis_off()
    tier_color = {"STRONG": "#27ae60", "CANDIDATE": "#2980b9",
                  "WEAK": "#e67e22", "REJECTED": "#c0392b"}.get(st_result.tier, "gray")
    ax_txt.text(0.02, 0.95, "Single-Transit Recommendation", fontsize=11,
                fontweight="bold", color=tier_color, va="top", transform=ax_txt.transAxes)
    wrapped = st_result.recommendation
    ax_txt.text(0.02, 0.78, wrapped, fontsize=9, va="top", transform=ax_txt.transAxes,
                wrap=True, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", fc="#f4f4f4", ec=tier_color, lw=1.5))

    fig.suptitle(f"Single-transit diagnostic -- {lc_data.target_id}", fontsize=13, fontweight="bold")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    lc_data: acq.LightCurveData,
    config: dict,
    model=None,
    scaler=None,
    run_bayesian: bool = True,
    run_validation: bool = False,  # real triceratops needs internet; off by default
    save_plot_path: str = None,
) -> dict:
    """
    Run every stage on an already-acquired LightCurveData object. This is
    the function both `run_pipeline_on_synthetic` and a real
    "download then process" script should call.
    """
    raw_flux = lc_data.flux.copy()

    seed_duration = det.estimate_duration_grid_seed(
        period_days=3.0, stellar_radius_rsun=lc_data.stellar_params.get("radius", 1.0) or 1.0
    )
    flatten_flux, trend_flux = det.detrend_light_curve(
        lc_data.time, lc_data.flux,
        expected_transit_duration_days=seed_duration,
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

    # ------------------------------------------------------------------ [NEW]
    # Single-transit search: always run alongside TLS so isolated transits
    # (long periods, first-observed events) are caught even when TLS finds
    # no periodic signal.  Results are stored in `result` and forwarded to
    # the diagnostic plot as an extra panel.
    # ------------------------------------------------------------------ [NEW]
    st_cfg = config.get("single_transit", {})
    single_transit_result = dtc.run_single_transit_search(
        lc_data.time, flatten_flux,
        snr_threshold=st_cfg.get("snr_threshold", 8.0),
        min_depth_ppm=st_cfg.get("min_depth_ppm", 200.0),
        max_depth_ppm=st_cfg.get("max_depth_ppm", 15_000.0),
        duration_grid_hrs=tuple(st_cfg.get("duration_grid_hrs", [3.0, 5.0, 7.0, 9.0, 12.0])),
    )

    result = {"target_id": lc_data.target_id, "tce": tce, "is_tce": tce.is_tce,
              "single_transit": single_transit_result}  # [CHANGED: added single_transit key]
    if not tce.is_tce:
        result["message"] = (
            f"No statistically significant periodic signal found "
            f"(SDE={tce.sde:.2f}, MES={tce.mes:.2f}, both below threshold). "
            "Pipeline stops here -- nothing to classify or validate."
        )
        # [NEW] Even without a periodic TCE, still produce a diagnostic plot
        # showing the single-transit search panel when a candidate was found.
        if single_transit_result.found:
            save_plot_path = save_plot_path or os.path.join(
                config["paths"]["outputs_dir"],
                f"{lc_data.target_id.replace(' ', '_')}_diagnostic.png"
            )
            os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
            _plot_single_transit_only(
                lc_data, raw_flux, trend_flux, flatten_flux,
                single_transit_result, save_plot_path,
            )
            result["plot_path"] = save_plot_path
        return result

    features = feat.extract_features(
        lc_data.time, flatten_flux, tce,
        centroid_col=lc_data.centroid_col, centroid_row=lc_data.centroid_row,
        stellar_params=lc_data.stellar_params, mission=lc_data.mission,
        global_view_bins=config["features"]["global_view_bins"],
        local_view_bins=config["features"]["local_view_bins"],
        local_view_half_width_in_durations=config["features"]["local_view_half_width_in_durations"],
    )
    result["features"] = features

    if model is not None and scaler is not None:
        predicted_class, class_probs = clf.predict(model, scaler, features)
    else:
        predicted_class, class_probs = "PLANET_CANDIDATE", {"PLANET_CANDIDATE": 1.0}
    fine_label = clf.refine_v_shape_subclass(features, predicted_class)
    result.update({
        "predicted_class": predicted_class,
        "class_probabilities": class_probs,
        "fine_grained_label": fine_label,
    })

    bayes_result = None
    if run_bayesian:
        bayes_result = bayes.run_bayesian_fit(
            lc_data.time, flatten_flux, lc_data.flux_err,
            period_guess=tce.period, t0_guess=tce.t0,
            rp_rs_guess=max(0.01, (tce.depth) ** 0.5), impact_param_guess=0.3,
            n_walkers=config["bayesian_fit"]["walkers"],
            burn_in_steps=config["bayesian_fit"]["burn_in_steps"],
            production_steps=config["bayesian_fit"]["production_steps"],
            rp_rs_min=config["bayesian_fit"]["radius_ratio_min"],
            rp_rs_max=config["bayesian_fit"]["radius_ratio_max"],
        )
        result["bayesian_fit"] = bayes_result

    validation_result = None
    if run_validation:
        try:
            tic_numeric = int("".join(ch for ch in lc_data.target_id if ch.isdigit()) or "0")
            validation_result = val.compute_fpp_nfpp(
                tic_numeric, lc_data.sectors or [1], lc_data.time, flatten_flux,
                float(lc_data.flux_err.mean()), tce.period, config["validation"],
            )
        except Exception as e:
            result["validation_error"] = str(e)
    if validation_result is None:
        validation_result = val.compute_fpp_nfpp_fallback(
            class_probs, features["centroid_shift_significance"],
            features["odd_even_depth_diff_sigma"], config["validation"],
        )
        result["validation_is_fallback"] = True
    result["validation"] = validation_result

    save_plot_path = save_plot_path or os.path.join(
        config["paths"]["outputs_dir"], f"{lc_data.target_id.replace(' ', '_')}_diagnostic.png"
    )
    os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
    viz.plot_diagnostic(
        lc_data, raw_flux, trend_flux, flatten_flux, tce,
        predicted_class, class_probs, fine_label,
        bayes_result=bayes_result, validation_result=validation_result,
        single_transit_result=single_transit_result,  # [NEW]
        save_path=save_plot_path,
    )
    result["plot_path"] = save_plot_path
    return result


def run_pipeline_on_synthetic(
    label: str, config: dict, model=None, scaler=None, seed=None,
    run_bayesian: bool = True, run_validation: bool = False,
    save_plot_path: str = None, **simulate_kwargs,
) -> dict:
    """Convenience wrapper: simulate a light curve of the given class, then run the full pipeline on it."""
    lc_data = acq.simulate_light_curve(label=label, seed=seed, **simulate_kwargs)
    return run_pipeline(
        lc_data, config, model=model, scaler=scaler,
        run_bayesian=run_bayesian, run_validation=run_validation, save_plot_path=save_plot_path,
    )
