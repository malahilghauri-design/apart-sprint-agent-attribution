"""Experiment runner: simulate, split, train, evaluate, save results.

Usage: python src/train.py
Writes results/metrics.json, data/traces_summary.csv, figures/*.png
All data is simulated; see README.md for generative assumptions.

Two training regimes are compared honestly:
- standard: train on normal traces only (the original experiment).
- adversarial: train on normal traces plus a separate evasive
  training set (types 5et/6et, seed 999) whose evasion parameters
  differ from the evasive test set (types 5e/6e, seed 123), which
  stays untouched. Class weights balance the extra evasive traces.
A stronger evasive stress test (types 5es/6es, seed 2024) is also
reported separately. No test set is ever trained on.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from simulator import simulate_dataset
from features import (ALL_FEATURES, TIMING_FEATURES, BEHAVIOUR_FEATURES,
                      ROBUST_FEATURES, ORIGINAL_FEATURES, extract)

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["4", "5", "6"]
CLASS_NAMES = {"4": "loosely steered", "5": "closely steered", "6": "hijacked"}
LABEL_OF = {"5e": "5", "6e": "6", "5et": "5", "6et": "6",
            "5es": "5", "6es": "6"}
SEEDS = [0, 1, 2, 3, 4]


def build_xy(traces):
    X = np.array([extract(t) for t in traces])
    y = np.array([LABEL_OF.get(t["actor"], t["actor"]) for t in traces])
    return X, y


def make_models(balanced=False):
    cw = "balanced" if balanced else None
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, class_weight=cw))
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                                class_weight="balanced_subsample" if balanced else None)
    hgb = HistGradientBoostingClassifier(random_state=0, class_weight=cw)
    ensemble = VotingClassifier(
        estimators=[("lr", make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=1000, class_weight=cw))),
                    ("rf", RandomForestClassifier(
                        n_estimators=300, random_state=0, n_jobs=-1,
                        class_weight="balanced_subsample" if balanced else None)),
                    ("hgb", HistGradientBoostingClassifier(
                        random_state=0, class_weight=cw))],
        voting="soft")
    return {"logistic_regression": lr, "random_forest": rf,
            "hist_gradient_boosting": hgb, "soft_voting_ensemble": ensemble}


def score(model, X, y):
    pred = model.predict(X)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def main():
    traces = simulate_dataset(600, CLASSES, seed=42)
    evasive = simulate_dataset(300, ["5e", "6e"], seed=123)
    evasive_train = simulate_dataset(300, ["5et", "6et"], seed=999)
    strong = simulate_dataset(300, ["5es", "6es"], seed=2024)
    X, y = build_xy(traces)
    X_ev, y_ev = build_xy(evasive)
    X_evt, y_evt = build_xy(evasive_train)
    X_st, y_st = build_xy(strong)

    summary = pd.DataFrame(X, columns=ALL_FEATURES)
    summary["actor"] = y
    summary.to_csv(ROOT / "data" / "traces_summary.csv", index=False)

    def idx(names):
        return [ALL_FEATURES.index(f) for f in names]

    feature_sets = {
        "timing_only": idx(TIMING_FEATURES),
        "behaviour_only": idx(BEHAVIOUR_FEATURES),
        "combined_original": idx(ORIGINAL_FEATURES),
        "behaviour_plus_robust": idx(BEHAVIOUR_FEATURES + ROBUST_FEATURES),
        "combined_robust": idx(ALL_FEATURES),
    }

    results = {
        "dataset": {
            "traces_per_class": 600, "classes": CLASSES,
            "evasive_test_per_variant": 300,
            "evasive_train_per_variant": 300,
            "strong_evasive_per_variant": 300,
            "seeds": {"normal": 42, "evasive_test": 123,
                      "evasive_train": 999, "strong_evasive": 2024},
            "note": "all data simulated; evasive train parameters differ "
                    "from evasive test; no test set trained on",
        },
        "models": {},
    }
    keep = {}
    for regime in ["standard", "adversarial"]:
        balanced = regime == "adversarial"
        for fs_name, cols in feature_sets.items():
            for model_name in make_models(balanced):
                accs, f1s, evs, sts = [], [], [], []
                for seed in SEEDS:
                    X_tr, X_te, y_tr, y_te = train_test_split(
                        X[:, cols], y, test_size=0.25, stratify=y,
                        random_state=seed)
                    if balanced:
                        X_tr = np.vstack([X_tr, X_evt[:, cols]])
                        y_tr = np.concatenate([y_tr, y_evt])
                    model = make_models(balanced)[model_name]
                    model.fit(X_tr, y_tr)
                    acc, f1 = score(model, X_te, y_te)
                    accs.append(acc); f1s.append(f1)
                    evs.append(accuracy_score(y_ev, model.predict(X_ev[:, cols])))
                    sts.append(accuracy_score(y_st, model.predict(X_st[:, cols])))
                    if seed == SEEDS[0]:
                        keep[(regime, fs_name, model_name)] = (
                            model, X_te, y_te, model.predict(X_te))
                entry = {
                    "accuracy_mean": float(np.mean(accs)),
                    "accuracy_std": float(np.std(accs)),
                    "macro_f1_mean": float(np.mean(f1s)),
                    "macro_f1_std": float(np.std(f1s)),
                    "evasive_accuracy_mean": float(np.mean(evs)),
                    "evasive_accuracy_std": float(np.std(evs)),
                    "strong_evasive_accuracy_mean": float(np.mean(sts)),
                    "strong_evasive_accuracy_std": float(np.std(sts)),
                }
                results["models"].setdefault(regime, {}).setdefault(
                    fs_name, {})[model_name] = entry
                print(regime, fs_name, model_name,
                      "acc %.3f" % np.mean(accs),
                      "macroF1 %.3f" % np.mean(f1s),
                      "evasive %.3f" % np.mean(evs),
                      "strong %.3f" % np.mean(sts))

    # Calibration check on the best setup: does calibrating the ensemble
    # (behaviour plus robust, adversarial training) help probability
    # quality on the evasive test set? Accuracy is reported too.
    cols = feature_sets["behaviour_plus_robust"]
    cal_rows = {"uncalibrated": [], "calibrated": []}
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X[:, cols], y, test_size=0.25, stratify=y, random_state=seed)
        X_tr = np.vstack([X_tr, X_evt[:, cols]])
        y_tr = np.concatenate([y_tr, y_evt])
        base = make_models(balanced=True)["soft_voting_ensemble"]
        base.fit(X_tr, y_tr)
        cal = CalibratedClassifierCV(
            make_models(balanced=True)["soft_voting_ensemble"], cv=3)
        cal.fit(X_tr, y_tr)
        for name, model in [("uncalibrated", base), ("calibrated", cal)]:
            proba = model.predict_proba(X_ev[:, cols])
            cal_rows[name].append({
                "evasive_accuracy": float(accuracy_score(
                    y_ev, model.predict(X_ev[:, cols]))),
                "evasive_log_loss": float(log_loss(
                    y_ev, proba, labels=CLASSES)),
            })
    results["calibration_check"] = {
        name: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        for name, rows in cal_rows.items()}
    print("calibration check", results["calibration_check"])

    # Per-class report and confusion figures for the headline models.
    headline = [("standard", "combined_original", "logistic_regression"),
                ("standard", "combined_original", "random_forest"),
                ("adversarial", "behaviour_plus_robust", "soft_voting_ensemble")]
    for regime, fs_name, model_name in headline:
        model, X_te, y_te, pred = keep[(regime, fs_name, model_name)]
        entry = results["models"][regime][fs_name][model_name]
        entry["per_class_seed0"] = classification_report(
            y_te, pred, labels=CLASSES, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_te, pred, labels=CLASSES)
        entry["confusion_matrix_seed0"] = cm.tolist()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap="Blues")
        labels = [CLASS_NAMES[c] for c in CLASSES]
        ax.set_xticks(range(3), labels, rotation=20, ha="left")
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title("Confusion matrix, %s %s (simulated data)"
                     % (regime, model_name))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        fig.tight_layout()
        fig.savefig(ROOT / "figures" / ("confusion_%s_%s.png"
                                       % (regime, model_name)), dpi=150)
        plt.close(fig)

    # Logistic regression coefficients on behaviour plus robust features.
    lr_model = keep[("adversarial", "behaviour_plus_robust",
                     "logistic_regression")][0]
    lr = lr_model.named_steps["logisticregression"]
    coef = pd.DataFrame(
        lr.coef_, index=[CLASS_NAMES[c] for c in CLASSES],
        columns=BEHAVIOUR_FEATURES + ROBUST_FEATURES)
    results["logistic_coefficients_robust"] = coef.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(8, 7))
    importance = coef.abs().mean().sort_values()
    ax.barh(importance.index, importance.values, color="#7a1f2b")
    ax.set_xlabel("mean |coefficient| across classes")
    ax.set_title("Robust logistic regression feature importance (simulated data)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Evasive accuracy comparison figure.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    setups = [
        ("standard", "combined_original", "logistic_regression", "combined LR (before)"),
        ("standard", "combined_original", "random_forest", "combined RF (before)"),
        ("standard", "behaviour_only", "random_forest", "behaviour RF"),
        ("standard", "behaviour_plus_robust", "logistic_regression", "robust LR"),
        ("adversarial", "behaviour_plus_robust", "logistic_regression", "robust LR + adv train"),
        ("adversarial", "behaviour_plus_robust", "soft_voting_ensemble", "robust ensemble + adv train"),
        ("adversarial", "combined_robust", "soft_voting_ensemble", "all features ensemble + adv train"),
    ]
    x = np.arange(len(setups))
    ev = [results["models"][r][f][m]["evasive_accuracy_mean"]
          for r, f, m, _ in setups]
    st = [results["models"][r][f][m]["strong_evasive_accuracy_mean"]
          for r, f, m, _ in setups]
    ax.bar(x - 0.2, ev, 0.4, label="evasive test", color="#7a1f2b")
    ax.bar(x + 0.2, st, 0.4, label="strong evasive stress test", color="#c98a94")
    ax.set_xticks(x, [s[3] for s in setups], rotation=25, ha="left")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("Evasive accuracy by setup (simulated data, five seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "evasive_accuracy.png", dpi=150)
    plt.close(fig)

    # Timing distribution per actor type (log gap).
    fig, ax = plt.subplots(figsize=(7, 4))
    for actor in CLASSES + ["5e", "6e", "5es", "6es"]:
        pool = traces + evasive + strong
        gaps = np.concatenate([t["gaps"] for t in pool if t["actor"] == actor])
        ax.hist(np.log10(gaps + 0.1), bins=40, alpha=0.4, density=True,
                label="type %s" % actor)
    ax.set_xlabel("log10(inter-action gap, seconds)")
    ax.set_ylabel("density")
    ax.set_title("Simulated inter-action gap distribution by actor type")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "timing_distribution.png", dpi=150)
    plt.close(fig)

    with open(ROOT / "results" / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("wrote results/metrics.json, data/traces_summary.csv, figures/")


if __name__ == "__main__":
    main()
