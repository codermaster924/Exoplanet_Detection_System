"""
test_pipeline_synthetic.py
-----------------------------
Basic end-to-end sanity tests using the synthetic light curve generator
(no internet access required). Run with:

    python -m pytest tests/
or simply:
    python tests/test_pipeline_synthetic.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import data_acquisition as acq
import detrending as det
import detection as dtc
import feature_extraction as feat
import classification as clf
import pipeline as pipe
import validation as val


def test_simulate_light_curve_all_classes():
    for label in clf.CLASSES:
        lc = acq.simulate_light_curve(label=label, seed=1)
        assert len(lc) > 1000
        assert lc.flux.min() > 0.5 and lc.flux.max() < 1.5


def test_detrend_preserves_length():
    lc = acq.simulate_light_curve(label="PLANET_CANDIDATE", seed=1)
    seed_dur = det.estimate_duration_grid_seed(period_days=3.0)
    flat, trend = det.detrend_light_curve(lc.time, lc.flux, expected_transit_duration_days=seed_dur)
    assert len(flat) == len(lc.time) == len(trend)


def test_tls_recovers_injected_period():
    lc = acq.simulate_light_curve(label="PLANET_CANDIDATE", period_days=4.0, rp_rs=0.04, impact_param=0.2, seed=2)
    seed_dur = det.estimate_duration_grid_seed(period_days=4.0)
    flat, _ = det.detrend_light_curve(lc.time, lc.flux, expected_transit_duration_days=seed_dur)
    tce = dtc.run_tls_search(lc.time, flat, period_min_days=0.5, period_max_days=15.0,
                              oversampling_factor=1, duration_grid_step=1.4)
    assert tce.is_tce
    assert abs(tce.period - 4.0) < 0.05


def test_feature_extraction_returns_all_declared_features():
    lc = acq.simulate_light_curve(label="PLANET_CANDIDATE", seed=2)
    seed_dur = det.estimate_duration_grid_seed(period_days=3.0)
    flat, _ = det.detrend_light_curve(lc.time, lc.flux, expected_transit_duration_days=seed_dur)
    tce = dtc.run_tls_search(lc.time, flat, period_min_days=0.5, period_max_days=15.0,
                              oversampling_factor=1, duration_grid_step=1.4)
    features = feat.extract_features(lc.time, flat, tce, centroid_col=lc.centroid_col,
                                      centroid_row=lc.centroid_row, stellar_params=lc.stellar_params,
                                      mission=lc.mission)
    for name in feat.FEATURE_NAMES:
        assert name in features


def test_refine_v_shape_subclass_returns_known_taxonomy_label():
    all_known = set()
    for items in clf.CLASS_TAXONOMY_MAP.values():
        all_known.update(items)
    dummy_features = {"centroid_shift_significance": 5.0, "v_shape_score": 0.9,
                       "depth_too_large_for_planet": 1.0, "implied_companion_radius_rjup": 1.0,
                       "flat_bottom_fraction": 0.1, "transit_count": 3}
    for predicted_class in clf.CLASSES:
        label = clf.refine_v_shape_subclass(dummy_features, predicted_class)
        assert label in all_known


def test_validation_classify_thresholds():
    thresholds = pipe.load_config()["validation"]
    assert val.classify_validation(0.01, 0.0005, thresholds) == "VALIDATED_PLANET"
    assert val.classify_validation(0.30, 0.0005, thresholds) == "POSSIBLE_PLANET"
    assert val.classify_validation(0.90, 0.20, thresholds) == "FALSE_POSITIVE"


def test_full_pipeline_runs_without_model():
    """End-to-end run with no trained model yet (default-class fallback), no Bayesian fit, no triceratops."""
    config = pipe.load_config()
    result = pipe.run_pipeline_on_synthetic(
        "PLANET_CANDIDATE", config, model=None, scaler=None, seed=5,
        run_bayesian=False, run_validation=False, save_plot_path="outputs/test_plot.png",
    )
    assert result["is_tce"] in (True, False)
    if result["is_tce"]:
        assert "predicted_class" in result
        assert os.path.exists(result["plot_path"])


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(f"Running {t.__name__} ...", end=" ")
        t()
        print("OK")
    print(f"\nAll {len(tests)} tests passed.")
