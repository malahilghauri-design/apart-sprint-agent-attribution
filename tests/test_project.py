import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from simulator import simulate_dataset, simulate_trace
from features import (ALL_FEATURES, ROBUST_FEATURES, ORIGINAL_FEATURES,
                      extract)


def test_simulator_deterministic():
    a = simulate_dataset(5, ["4", "5", "6"], seed=7)
    b = simulate_dataset(5, ["4", "5", "6"], seed=7)
    for ta, tb in zip(a, b):
        assert np.allclose(ta["gaps"], tb["gaps"])
        assert (ta["actions"] == tb["actions"]).all()


def test_trace_shapes_and_labels():
    rng = np.random.default_rng(0)
    for actor in ["4", "5", "6", "5e", "6e", "5et", "6et", "5es", "6es"]:
        t = simulate_trace(rng, actor)
        n = len(t["gaps"])
        assert 40 <= n <= 80
        assert len(t["actions"]) == n == len(t["resp_len"]) == len(t["inbound"])
        assert (t["gaps"] > 0).all()
        assert 0 <= t["start_hour"] < 24


def test_feature_vector_complete_and_finite():
    traces = simulate_dataset(
        10, ["4", "5", "6", "5e", "6e", "5et", "6et", "5es", "6es"], seed=3)
    for t in traces:
        feats = extract(t)
        assert len(feats) == len(ALL_FEATURES)
        assert np.isfinite(feats).all()


def test_robust_features_present_and_original_order_kept():
    # Original 20 features keep their order so before/after results
    # stay comparable; robust features are appended after them.
    assert ALL_FEATURES[:len(ORIGINAL_FEATURES)] == ORIGINAL_FEATURES
    assert len(ROBUST_FEATURES) >= 20
    assert len(ALL_FEATURES) == len(ORIGINAL_FEATURES) + len(ROBUST_FEATURES)


def test_robust_features_ignore_pure_delay_scaling():
    # Multiplying every gap by a constant (a pure delay change) must
    # not move the ratio and rank based robust features.
    rng = np.random.default_rng(5)
    trace = simulate_trace(rng, "6")
    scaled = dict(trace, gaps=trace["gaps"] * 20.0)
    base = dict(zip(ALL_FEATURES, extract(trace)))
    moved = dict(zip(ALL_FEATURES, extract(scaled)))
    for name in ["log_gap_std", "gap_iqr_ratio", "gap_p90_p10_ratio",
                 "gap_rank_autocorr", "gap_direction_change_rate",
                 "relative_burst_frac", "below_median_run_frac",
                 "exec_frac", "conditional_transition_entropy"]:
        assert abs(base[name] - moved[name]) < 1e-9, name


def test_classifier_pipeline_learns():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    traces = simulate_dataset(150, ["4", "5", "6"], seed=11)
    X = np.array([extract(t) for t in traces])
    y = np.array([t["actor"] for t in traces])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_tr, y_tr)
    assert model.score(X_te, y_te) > 0.85
