"""
visualize.py
-------------
Stage 8 (final) of the pipeline: render the multi-panel diagnostic plot
described in the spec --

  * Panel 1: full, unbinned light curve with the detrending spline overlaid.
  * Panel 2: phase-folded local view, raw flux + 1/2/3-sigma posterior
    predictive bands drawn from the MCMC trace, with the best-fit transit
    model overlaid.
  * Panel 3: centroid motion (column & row) across the transit window.
  * Text annotations: period, depth, duration, classification, FPP/NFPP.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def _phase_fold(time, period, t0):
    return ((time - t0 + 0.5 * period) % period) / period - 0.5


def plot_diagnostic(
    lc_data,            # data_acquisition.LightCurveData (post-detrend flux not required here)
    raw_flux,
    trend_flux,
    flatten_flux,
    tce,                 # detection.TCEResult
    predicted_class: str,
    class_probabilities: dict,
    fine_grained_label: str,
    bayes_result=None,   # bayesian_fit.BayesianFitResult or None
    validation_result=None,  # validation.ValidationResult or None
    single_transit_result=None,  # detection.SingleTransitResult or None  [NEW]
    save_path: str = "outputs/diagnostic_plot.png",
):
    time = lc_data.time
    period, t0, duration = tce.period, tce.t0, tce.duration

    # If a single-transit result is present, add an extra row for it
    _show_st_panel = single_transit_result is not None and single_transit_result.found
    if _show_st_panel:
        fig = plt.figure(figsize=(13, 13))
        gs = gridspec.GridSpec(4, 2, height_ratios=[1.1, 1.3, 0.9, 1.1], hspace=0.50, wspace=0.3)
    else:
        fig = plt.figure(figsize=(13, 10))
        gs = gridspec.GridSpec(3, 2, height_ratios=[1.1, 1.3, 0.9], hspace=0.45, wspace=0.3)

    # ---- Panel 1: full light curve + trend -----------------------------
    ax_full = fig.add_subplot(gs[0, :])
    ax_full.plot(time, raw_flux, ".", ms=2, color="#7f8c8d", alpha=0.5, label="Raw PDCSAP flux")
    ax_full.plot(time, trend_flux, "-", lw=1.5, color="#e74c3c", label="Biweight trend (wotan)")
    ax_full.set_xlabel("Time [days]")
    ax_full.set_ylabel("Normalized flux")
    ax_full.set_title(f"{lc_data.target_id}  ({lc_data.mission})  -- full light curve")
    ax_full.legend(loc="upper right", fontsize=8)

    # ---- Panel 2: phase-folded local view + posterior bands ------------
    ax_local = fig.add_subplot(gs[1, 0])
    phase = _phase_fold(time, period, t0)
    window = (duration / period) * 3.0
    mask = np.abs(phase) < window
    ax_local.plot(phase[mask] * 24 * (period), flatten_flux[mask], ".", ms=3, color="#34495e", alpha=0.5,
                  label="Detrended flux")

    if bayes_result is not None:
        model_time = np.linspace(t0 - window * period, t0 + window * period, 500)
        samples = bayes_result.samples
        n_draws = min(300, samples.shape[0])
        rng = np.random.default_rng(0)
        draw_idx = rng.choice(samples.shape[0], size=n_draws, replace=False)

        import sys
        import os
        sys.path.insert(0, os.path.dirname(__file__))
        from bayesian_fit import _model_flux

        model_curves = np.array([
            _model_flux(samples[i], model_time) for i in draw_idx
            if _model_flux(samples[i], model_time) is not None
        ])
        if len(model_curves) > 0:
            model_phase_hours = _phase_fold(model_time, period, t0) * 24 * period
            for sigma, alpha, color in [(3, 0.15, "#3498db"), (2, 0.25, "#3498db"), (1, 0.4, "#3498db")]:
                lo = np.percentile(model_curves, 50 - sigma * 34.0 / 3.0 if sigma <= 3 else 0.1, axis=0)
                hi = np.percentile(model_curves, 50 + sigma * 34.0 / 3.0 if sigma <= 3 else 99.9, axis=0)
                order = np.argsort(model_phase_hours)
                ax_local.fill_between(
                    model_phase_hours[order], lo[order], hi[order],
                    color=color, alpha=alpha, lw=0,
                    label=f"{sigma}-sigma posterior" if sigma == 1 else None,
                )
            best_curve = np.median(model_curves, axis=0)
            order = np.argsort(model_phase_hours)
            ax_local.plot(model_phase_hours[order], best_curve[order], "-", color="#2c3e50", lw=2,
                          label="Best-fit model")

    ax_local.set_xlabel("Hours from mid-transit")
    ax_local.set_ylabel("Normalized flux")
    ax_local.set_title("Phase-folded local view")
    ax_local.legend(loc="lower right", fontsize=7)

    # ---- Panel 3: centroid motion ---------------------------------------
    ax_cent = fig.add_subplot(gs[1, 1])
    if lc_data.centroid_col is not None and lc_data.centroid_row is not None:
        mask_full = np.abs(phase) < window
        ax_cent.plot(phase[mask_full] * 24 * period, lc_data.centroid_col[mask_full], ".", ms=3,
                     color="#27ae60", alpha=0.6, label="Column centroid")
        ax_cent.plot(phase[mask_full] * 24 * period, lc_data.centroid_row[mask_full], ".", ms=3,
                     color="#8e44ad", alpha=0.6, label="Row centroid")
        ax_cent.axvspan(-duration / 2 * 24, duration / 2 * 24, color="gray", alpha=0.15)
        ax_cent.set_xlabel("Hours from mid-transit")
        ax_cent.set_ylabel("Centroid offset [pixels]")
        ax_cent.set_title("Centroid motion (X / Y)")
        ax_cent.legend(loc="upper right", fontsize=7)
    else:
        ax_cent.text(0.5, 0.5, "No centroid data available", ha="center", va="center")
        ax_cent.set_axis_off()

    # ---- Panel 4 (optional): single-transit zoom + all candidates ------
    if _show_st_panel:
        st = single_transit_result
        ax_st_zoom = fig.add_subplot(gs[3, 0])
        ax_st_all  = fig.add_subplot(gs[3, 1])

        # Zoom into the strongest single-transit candidate
        half_win_days = (st.best_duration_hrs / 24.0) * 3.0
        mask_st = (time >= st.best_t0 - half_win_days) & (time <= st.best_t0 + half_win_days)
        if mask_st.sum() > 3:
            t_rel = (time[mask_st] - st.best_t0) * 24.0  # hours relative to mid-transit
            ax_st_zoom.plot(t_rel, flatten_flux[mask_st], ".", ms=4,
                            color="#2c3e50", alpha=0.7, label="Detrended flux")
            # Shade the transit window
            ax_st_zoom.axvspan(-st.best_duration_hrs / 2, st.best_duration_hrs / 2,
                               color="#e67e22", alpha=0.18, label="Transit window")
            ax_st_zoom.axvline(0, color="#e67e22", lw=1.5, ls="--", alpha=0.8)
            ax_st_zoom.axhline(1.0, color="gray", lw=0.8, ls=":")
            ax_st_zoom.set_xlabel("Hours from single-transit mid-point")
            ax_st_zoom.set_ylabel("Normalized flux")
            tier_color = {"STRONG": "#27ae60", "CANDIDATE": "#2980b9",
                          "WEAK": "#e67e22", "REJECTED": "#c0392b"}.get(st.tier, "gray")
            ax_st_zoom.set_title(
                f"Single transit zoom  [SNR={st.best_snr:.1f}, "
                f"depth={st.best_depth_ppm:.0f} ppm, "
                f"conf={st.confidence_score:.0f}/100]",
                color=tier_color, fontsize=9,
            )
            ax_st_zoom.legend(loc="lower right", fontsize=7)
        else:
            ax_st_zoom.text(0.5, 0.5, "Insufficient data around\nsingle-transit candidate",
                            ha="center", va="center", fontsize=9)
            ax_st_zoom.set_axis_off()

        # Bar chart: top candidates by confidence
        ax_st_all.set_facecolor("#f9f9f9")
        if st.all_candidates:
            top_n = st.all_candidates[:min(8, len(st.all_candidates))]
            labels = [f"t={c['t0']:.2f}d\n{c['duration_hrs']:.0f}hr" for c in top_n]
            confs  = [c["confidence"] for c in top_n]
            colors = [
                "#27ae60" if c >= 80 else "#2980b9" if c >= 60 else "#e67e22"
                for c in confs
            ]
            bars = ax_st_all.barh(range(len(top_n)), confs, color=colors, height=0.6)
            ax_st_all.set_yticks(range(len(top_n)))
            ax_st_all.set_yticklabels(labels, fontsize=7)
            ax_st_all.set_xlabel("Confidence score (0–100)")
            ax_st_all.set_title("Top single-transit candidates", fontsize=9)
            ax_st_all.axvline(80, color="#27ae60", lw=1.2, ls="--", alpha=0.7, label="Strong (80)")
            ax_st_all.axvline(60, color="#2980b9", lw=1.0, ls=":", alpha=0.7, label="Candidate (60)")
            ax_st_all.set_xlim(0, 105)
            ax_st_all.legend(fontsize=7)
            ax_st_all.invert_yaxis()
        else:
            ax_st_all.set_axis_off()

    # ---- Text annotation panel ------------------------------------------
    ax_text = fig.add_subplot(gs[2, :])
    ax_text.set_axis_off()

    top_class_prob = class_probabilities.get(predicted_class, 0.0)
    lines = [
        f"Period: {period:.5f} d      Mid-transit (t0): {t0:.5f}      "
        f"Duration: {duration * 24:.2f} hr      Depth: {tce.depth * 1e6:.0f} ppm      "
        f"SDE: {tce.sde:.1f}   MES: {tce.mes:.1f}",
        f"Classifier output: {predicted_class}  (p={top_class_prob:.2f})   ->  refined source: {fine_grained_label}",
    ]
    if bayes_result is not None:
        p16, p50, p84 = bayes_result.percentiles["rp_rs"]
        b16, b50, b84 = bayes_result.percentiles["impact_param"]
        lines.append(
            f"Posterior Rp/Rs = {p50:.4f} (+{p84 - p50:.4f} / -{p50 - p16:.4f})   "
            f"Impact parameter b = {b50:.3f} (+{b84 - b50:.3f} / -{b50 - b16:.3f})"
        )
    if validation_result is not None:
        lines.append(
            f"FPP = {validation_result.fpp * 100:.2f}%   NFPP = {validation_result.nfpp * 100:.2f}%   "
            f"-->  Validation status: {validation_result.status}"
        )
    if single_transit_result is not None:
        lines.append(
            f"Single-transit search: {single_transit_result.tier}  "
            f"(conf={single_transit_result.confidence_score:.0f}/100, "
            f"SNR={single_transit_result.best_snr:.1f}, "
            f"depth={single_transit_result.best_depth_ppm:.0f} ppm)"
        )

    ax_text.text(0.01, 0.85, "\n\n".join(lines), va="top", ha="left", fontsize=10.5,
                 family="monospace", transform=ax_text.transAxes)

    fig.suptitle(f"Diagnostic summary -- {lc_data.target_id}", fontsize=14, fontweight="bold")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path
