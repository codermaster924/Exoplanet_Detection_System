"""
classification.py
-------------------
Stage 5 of the pipeline: a Random Forest classifier replaces the spec's
multi-branch CNN (see feature_extraction.py for why -- scalar engineered
features instead of raw flux arrays generalize better across Kepler/TESS
and are exactly what Random Forest wants as input).

This module has two layers:

1. A 6-class Random Forest over the engineered features
   (PLANET_CANDIDATE / ECLIPSING_BINARY_ONTARGET / BACKGROUND_BLEND /
   STELLAR_VARIABILITY / INSTRUMENTAL_FALSE_POSITIVE / OTHER_UNKNOWN).
   Trained with GroupKFold so multiple transits/sectors from the same
   star never leak across the train/validation split (this is the exact
   requirement called out in the spec for the CNN's training and applies
   identically to the Random Forest).

2. `refine_v_shape_subclass(...)`: once the RF flags something as a
   V-shaped false positive, this maps it down into the finer taxonomy you
   provided (eclipsing binary vs. background blend vs. instrumental cause,
   etc.) using simple, auditable rules built on the same engineered
   features. A handful of the finest-grained labels in your taxonomy
   (e.g. "machinery issues" vs. "thermal fluctuations", or "asteroid" vs.
   "satellite reflection") are not distinguishable from light-curve +
   centroid features alone -- they need engineering telemetry or external
   ephemeris cross-matching that's out of scope here. Those are grouped
   under the closest distinguishable parent category, with a comment
   noting what extra data would be needed to split them further.

3. `calibrate_confidence(...)` [NEW]: annotates every prediction with a
   HIGH / MEDIUM / LOW confidence tier and a human-readable list of
   reasons explaining what drove the uncertainty. This is purely
   post-hoc -- it reads the probability vector and the same engineered
   features the RF already used, so it adds zero training overhead.

   Confidence tiers (tunable via the thresholds at the top of the file):
     HIGH   -- top-class prob >= 0.80 AND margin over runner-up >= 0.40
     MEDIUM -- top-class prob >= 0.55 AND margin >= 0.20
     LOW    -- anything else

   Reason messages are keyed on specific numeric thresholds so every
   astronomer can audit the rule that fired, not just read a label.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

from feature_extraction import FEATURE_NAMES

# ---------------------------------------------------------------------------
# Confidence-tier thresholds  (edit here to tune globally)
# ---------------------------------------------------------------------------
_HIGH_TOP_PROB   = 0.80   # minimum top-class probability for HIGH
_HIGH_MARGIN     = 0.40   # minimum gap to runner-up for HIGH
_MEDIUM_TOP_PROB = 0.55   # minimum top-class probability for MEDIUM
_MEDIUM_MARGIN   = 0.20   # minimum gap to runner-up for MEDIUM

# Feature thresholds used by the reason generator
_LOW_SNR_THRESHOLD            = 10.0   # signal-to-noise below this → "Low SNR"
_SHALLOW_DEPTH_THRESHOLD      = 0.003  # fractional depth below this → "Shallow transit"
_FEW_TRANSITS_THRESHOLD       = 3      # transit_count below this → "Few observed transits"
_HIGH_SCATTER_THRESHOLD       = 0.005  # out-of-transit scatter above this → "High scatter"
_MODERATE_CENTROID_THRESHOLD  = 1.5    # centroid_shift_significance; mild off-target hint
_STRONG_CENTROID_THRESHOLD    = 2.0    # centroid_shift_significance; strong off-target hint
_MODERATE_V_SHAPE_THRESHOLD   = 0.5    # v_shape_score above this but class=PLANET → suspicious
_STRONG_V_SHAPE_THRESHOLD     = 0.7    # v_shape_score above this → strong FP signal
_SECONDARY_ECLIPSE_THRESHOLD  = 0.3    # secondary_eclipse_depth relative to primary

CLASSES = [
    "PLANET_CANDIDATE",
    "ECLIPSING_BINARY_ONTARGET",
    "BACKGROUND_BLEND",
    "STELLAR_VARIABILITY",
    "INSTRUMENTAL_FALSE_POSITIVE",
    "OTHER_UNKNOWN",
]

# Maps each of the 6 model classes down to the fine-grained taxonomy you
# supplied. This is documentation + the lookup table used by
# refine_v_shape_subclass() below.
CLASS_TAXONOMY_MAP = {
    "PLANET_CANDIDATE": [
        "Genuine transiting planet (U-shaped, flat-bottomed transit)",
    ],
    "ECLIPSING_BINARY_ONTARGET": [
        "Eclipsing Binary Stars (most common)",
        "Grazing Eclipsing Binaries",
        "Triple Star Systems",
        "Transiting Brown Dwarfs",
    ],
    "BACKGROUND_BLEND": [
        "Background Eclipsing Binaries",
        "Stellar Blending/Stellar Contamination",
    ],
    "STELLAR_VARIABILITY": [
        "Variable Stars",
        "Starspots",
        "Circumstellar Dust Disks",
    ],
    "INSTRUMENTAL_FALSE_POSITIVE": [
        "Detector Response Issues",
        "Spacecraft Attitude Control Problems",
        "Radiation Hits",
        "Thermal Fluctuations",
        "Readout Artifacts",
        "CCD Grain Defects",
        "Data Gaps/Interpolation Errors",
        "Aperture Photometry Errors",
        "Background Subtraction Issues",
        "Instrumental Systematics",
        "Machinery Issues",
    ],
    "OTHER_UNKNOWN": [
        "Asteroids",
        "Satellite Reflections",
        "Cosmic Events",
        "Junk/Unclassified",
        "Unknown Astronomical Phenomena",
    ],
}


# ---------------------------------------------------------------------------
# Confidence calibration data structure
# ---------------------------------------------------------------------------

@dataclass
class ConfidenceReport:
    """
    Full confidence annotation attached to every prediction.

    Attributes
    ----------
    tier : str
        "HIGH", "MEDIUM", or "LOW"
    top_probability : float
        Raw RF probability for the predicted class (0-1).
    runner_up_class : str
        The class with the second-highest probability.
    runner_up_probability : float
        Probability of that runner-up class.
    margin : float
        top_probability - runner_up_probability.
    reasons : list[str]
        Human-readable explanations for *why* confidence is at this tier.
        Empty when tier == "HIGH" and no feature-level flags fired.
    feature_flags : dict[str, float]
        Raw values of the features that triggered a reason, for
        downstream logging / display without re-reading the feature dict.
    """
    tier: str
    top_probability: float
    runner_up_class: str
    runner_up_probability: float
    margin: float
    reasons: list[str] = field(default_factory=list)
    feature_flags: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """One-line string suitable for logging or a results table."""
        reason_str = "; ".join(self.reasons) if self.reasons else "No issues flagged"
        return (
            f"[{self.tier}]  top={self.top_probability:.0%}  "
            f"margin={self.margin:.0%} over {self.runner_up_class}  |  {reason_str}"
        )

    def pretty(self) -> str:
        """Multi-line human-readable block, matching the spec example output."""
        lines = [
            f"Confidence  : {self.tier}",
            f"Top prob    : {self.top_probability:.1%}",
            f"Runner-up   : {self.runner_up_class} ({self.runner_up_probability:.1%})",
            f"Margin      : {self.margin:.1%}",
        ]
        if self.reasons:
            lines.append("Reasons:")
            for r in self.reasons:
                lines.append(f"  - {r}")
        else:
            lines.append("Reasons     : No issues flagged")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_matrix(feature_dicts: list[dict]) -> np.ndarray:
    return np.array(
        [[fd.get(name, 0.0) for name in FEATURE_NAMES] for fd in feature_dicts],
        dtype=float,
    )


def _collect_feature_reasons(
    feature_dict: dict,
    predicted_class: str,
    prob_dict: dict,
) -> tuple[list[str], dict[str, float]]:
    """
    Inspect feature values and return (reasons, feature_flags).

    Each reason is a plain-English sentence that refers to the
    threshold that fired, so astronomers can audit the rule.
    feature_flags carries the raw values for the features mentioned.
    """
    reasons: list[str] = []
    flags: dict[str, float] = {}

    snr = feature_dict.get("snr", None)
    if snr is not None and snr < _LOW_SNR_THRESHOLD:
        reasons.append(f"Low SNR ({snr:.1f} < {_LOW_SNR_THRESHOLD}): transit hard to separate from noise")
        flags["snr"] = snr

    depth = feature_dict.get("transit_depth", None)
    if depth is not None and depth < _SHALLOW_DEPTH_THRESHOLD:
        reasons.append(
            f"Shallow transit depth ({depth:.4f} < {_SHALLOW_DEPTH_THRESHOLD}): "
            "marginal signal; more transits needed to confirm"
        )
        flags["transit_depth"] = depth

    tc = feature_dict.get("transit_count", None)
    if tc is not None and tc < _FEW_TRANSITS_THRESHOLD:
        reasons.append(
            f"Only {int(tc)} observed transit(s) (< {_FEW_TRANSITS_THRESHOLD}): "
            "period and shape poorly constrained"
        )
        flags["transit_count"] = float(tc)

    scatter = feature_dict.get("oot_scatter", None)
    if scatter is not None and scatter > _HIGH_SCATTER_THRESHOLD:
        reasons.append(
            f"High out-of-transit scatter ({scatter:.4f} > {_HIGH_SCATTER_THRESHOLD}): "
            "photometric noise may mimic or hide a transit"
        )
        flags["oot_scatter"] = scatter

    # Centroid hints -- context-sensitive
    cshift = feature_dict.get("centroid_shift_significance", None)
    if cshift is not None:
        if predicted_class == "PLANET_CANDIDATE" and cshift > _MODERATE_CENTROID_THRESHOLD:
            reasons.append(
                f"Centroid shift detected ({cshift:.2f}σ > {_MODERATE_CENTROID_THRESHOLD}σ): "
                "flux may originate from a nearby star, not the target"
            )
            flags["centroid_shift_significance"] = cshift
        elif predicted_class == "BACKGROUND_BLEND" and cshift < _MODERATE_CENTROID_THRESHOLD:
            reasons.append(
                f"Centroid shift weak ({cshift:.2f}σ < {_MODERATE_CENTROID_THRESHOLD}σ) for "
                "a BACKGROUND_BLEND call: could be on-target EB instead"
            )
            flags["centroid_shift_significance"] = cshift

    # V-shape hints -- suspicious if planet candidate shows a strong V-shape
    vs = feature_dict.get("v_shape_score", None)
    if vs is not None and predicted_class == "PLANET_CANDIDATE":
        if vs > _STRONG_V_SHAPE_THRESHOLD:
            reasons.append(
                f"V-shape score high ({vs:.2f} > {_STRONG_V_SHAPE_THRESHOLD}): "
                "transit shape more consistent with eclipsing binary than planet"
            )
            flags["v_shape_score"] = vs
        elif vs > _MODERATE_V_SHAPE_THRESHOLD:
            reasons.append(
                f"Mild V-shape signature ({vs:.2f} > {_MODERATE_V_SHAPE_THRESHOLD}): "
                "limb-darkening fit uncertain; consider EB follow-up"
            )
            flags["v_shape_score"] = vs

    # Secondary eclipse hints
    sec = feature_dict.get("secondary_eclipse_depth", None)
    pri = feature_dict.get("transit_depth", depth)
    if sec is not None and pri and pri > 0:
        ratio = sec / pri
        if ratio > _SECONDARY_ECLIPSE_THRESHOLD and predicted_class == "PLANET_CANDIDATE":
            reasons.append(
                f"Secondary eclipse depth is {ratio:.0%} of primary: "
                "thermal/reflected emission too high for a planet; likely EB"
            )
            flags["secondary_eclipse_depth"] = sec

    # Probability mass spread across competing classes
    sorted_probs = sorted(prob_dict.values(), reverse=True)
    if len(sorted_probs) >= 3 and sorted_probs[2] > 0.10:
        third_class = [c for c, p in sorted(prob_dict.items(), key=lambda kv: -kv[1])][2]
        reasons.append(
            f"Probability spread across ≥3 classes (3rd: {third_class} = {sorted_probs[2]:.0%}): "
            "model sees multiple plausible explanations"
        )

    return reasons, flags


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calibrate_confidence(
    predicted_class: str,
    prob_dict: dict,
    feature_dict: dict,
) -> ConfidenceReport:
    """
    Build a ConfidenceReport for a single prediction.

    Parameters
    ----------
    predicted_class : str
        The class returned by `predict()`.
    prob_dict : dict
        Full {class_name: probability} dict returned by `predict()`.
    feature_dict : dict
        The same feature dict passed into `predict()`.

    Returns
    -------
    ConfidenceReport
        Tier, margin, runner-up, and plain-English reasons.

    Examples
    --------
    >>> predicted, prob_dict = predict(model, scaler, features)
    >>> report = calibrate_confidence(predicted, prob_dict, features)
    >>> print(report.pretty())
    Confidence  : MEDIUM
    Top prob    : 64.0%
    Runner-up   : ECLIPSING_BINARY_ONTARGET (28.0%)
    Margin      : 36.0%
    Reasons:
      - Low SNR (7.3 < 10.0): transit hard to separate from noise
      - Shallow transit depth (0.0012 < 0.003): marginal signal; ...
    """
    sorted_items = sorted(prob_dict.items(), key=lambda kv: -kv[1])
    top_class, top_prob = sorted_items[0]
    runner_up_class, runner_up_prob = sorted_items[1] if len(sorted_items) > 1 else ("N/A", 0.0)
    margin = top_prob - runner_up_prob

    # Determine tier from probability geometry alone first
    if top_prob >= _HIGH_TOP_PROB and margin >= _HIGH_MARGIN:
        tier = "HIGH"
    elif top_prob >= _MEDIUM_TOP_PROB and margin >= _MEDIUM_MARGIN:
        tier = "MEDIUM"
    else:
        tier = "LOW"

    # Collect feature-level reasons regardless of tier;
    # if reasons fire on a HIGH prediction, downgrade it to MEDIUM so the
    # astronomer knows there is a physical caveat even though the RF is
    # numerically confident.
    reasons, flags = _collect_feature_reasons(feature_dict, predicted_class, prob_dict)
    if tier == "HIGH" and reasons:
        tier = "MEDIUM"
        reasons.insert(
            0,
            f"RF numerically confident ({top_prob:.0%}) but feature flags suggest caution (see below)"
        )

    # For LOW tier, prepend a clear probability-geometry explanation
    if tier == "LOW":
        reasons.insert(
            0,
            f"Low probability margin ({margin:.0%}): runner-up {runner_up_class} "
            f"at {runner_up_prob:.0%} is close; model genuinely uncertain"
        )

    return ConfidenceReport(
        tier=tier,
        top_probability=top_prob,
        runner_up_class=runner_up_class,
        runner_up_probability=runner_up_prob,
        margin=margin,
        reasons=reasons,
        feature_flags=flags,
    )


def train_random_forest(
    feature_dicts: list[dict],
    labels: list[str],
    groups: Optional[list] = None,
    n_estimators: int = 400,
    random_state: int = 42,
    n_splits: int = 5,
):
    """
    Train the Random Forest. If `groups` (e.g. TIC/KIC IDs) is provided,
    runs GroupKFold cross-validation first and prints a classification
    report for an honest estimate of generalization, then refits on the
    full dataset for the model you actually ship.

    Returns
    -------
    model : RandomForestClassifier (already fit on all data)
    scaler : StandardScaler (fit on all data; RF doesn't strictly need
             scaling, but it's kept so the same preprocessing pipeline can
             be reused if you ever swap in a model that does, e.g. an MLP)
    """
    X = _build_matrix(feature_dicts)
    y = np.array(labels)

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    if groups is not None:
        groups = np.array(groups)
        n_unique_groups = len(np.unique(groups))
        effective_splits = min(n_splits, n_unique_groups)
        if effective_splits >= 2:
            gkf = GroupKFold(n_splits=effective_splits)
            all_true, all_pred = [], []
            for train_idx, val_idx in gkf.split(X_scaled, y, groups):
                clf = RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    class_weight="balanced_subsample",
                )
                clf.fit(X_scaled[train_idx], y[train_idx])
                pred = clf.predict(X_scaled[val_idx])
                all_true.extend(y[val_idx])
                all_pred.extend(pred)
            print("=== GroupKFold cross-validation report (held-out stars) ===")
            print(classification_report(all_true, all_pred, zero_division=0))
        else:
            print("Not enough distinct groups for GroupKFold; skipping CV report.")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced_subsample",
    )
    model.fit(X_scaled, y)
    return model, scaler


def predict(model, scaler, feature_dict: dict) -> tuple[str, dict]:
    """Predict the top-level class + full probability dict for one signal."""
    X = _build_matrix([feature_dict])
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)[0]
    classes = model.classes_
    prob_dict = {str(c): float(p) for c, p in zip(classes, proba)}
    predicted = str(classes[int(np.argmax(proba))])
    return predicted, prob_dict


def predict_with_confidence(
    model,
    scaler,
    feature_dict: dict,
) -> tuple[str, dict, ConfidenceReport]:
    """
    Convenience wrapper: predict + calibrate in one call.

    Returns
    -------
    predicted_class : str
    prob_dict : dict[str, float]
    confidence : ConfidenceReport

    Example
    -------
    >>> predicted, probs, conf = predict_with_confidence(model, scaler, features)
    >>> print(f"{predicted}  ({probs[predicted]:.0%})")
    >>> print(conf.pretty())
    """
    predicted, prob_dict = predict(model, scaler, feature_dict)
    confidence = calibrate_confidence(predicted, prob_dict, feature_dict)
    return predicted, prob_dict, confidence


def save_model(model, scaler, model_path: str, scaler_path: str) -> None:
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)


def load_model(model_path: str, scaler_path: str):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def refine_v_shape_subclass(feature_dict: dict, predicted_class: str) -> str:
    """
    Given the RF's top-level call, pick the most likely fine-grained source
    from your taxonomy using simple, auditable rules on the engineered
    features. Only refines the false-positive branches; for
    PLANET_CANDIDATE it just returns the description directly.
    """
    if predicted_class == "PLANET_CANDIDATE":
        return CLASS_TAXONOMY_MAP["PLANET_CANDIDATE"][0]

    if predicted_class == "BACKGROUND_BLEND":
        return (
            "Background Eclipsing Binaries"
            if feature_dict.get("centroid_shift_significance", 0) > _STRONG_CENTROID_THRESHOLD
            else "Stellar Blending/Stellar Contamination"
        )

    if predicted_class == "ECLIPSING_BINARY_ONTARGET":
        if feature_dict.get("v_shape_score", 0) > 0.8 and feature_dict.get("depth_too_large_for_planet", 0):
            return "Grazing Eclipsing Binaries"
        if feature_dict.get("implied_companion_radius_rjup", 0) > 25:  # ~ stellar-mass companion regime
            return "Triple Star Systems"
        if 0.7 < feature_dict.get("implied_companion_radius_rjup", 0) <= 2.0:
            return "Transiting Brown Dwarfs"
        return "Eclipsing Binary Stars (most common)"

    if predicted_class == "STELLAR_VARIABILITY":
        return "Starspots" if feature_dict.get("flat_bottom_fraction", 0) < 0.2 else "Variable Stars"

    if predicted_class == "INSTRUMENTAL_FALSE_POSITIVE":
        # Without direct access to spacecraft engineering telemetry, the
        # most we can responsibly say from light-curve features alone is
        # "Instrumental Systematics" as the umbrella label. If your raw
        # `quality` bitmask flagged specific bits (cosmic ray, jitter,
        # scattered light) carry that bit name through here for a sharper
        # answer -- see pipeline.py for where to hook that in.
        return "Instrumental Systematics"

    if predicted_class == "OTHER_UNKNOWN":
        return "Junk/Unclassified" if feature_dict.get("transit_count", 0) > 1 else "Asteroids"

    return "Unknown Astronomical Phenomena"
