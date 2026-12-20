"""Headline statistics, paired tests and latency for simulated traces.

All data is simulated. Two parts:
1. Flatten results/metrics.json (5 split seeds, 40 setups) into
   results/model_comparison.csv with seed based 95 percent intervals.
2. Retrain a named set of setups on split seed 0 with the same simulator
   seeds as src/train.py, measure fit and predict latency, and run paired
   exact McNemar tests on the same 600 simulated evasive test traces and
   the same 600 simulated strong evasive traces. Holm correction is
   applied within each test family.
Writes results/headline_stats.json and figures/model_comparison.png.
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from simulator import simulate_dataset
from features import (ALL_FEATURES, TIMING_FEATURES, BEHAVIOUR_FEATURES,
                      ROBUST_FEATURES, ORIGINAL_FEATURES, extract)
CLASSES = ["4", "5", "6"]
LABEL_OF = {"5e": "5", "6e": "6", "5et": "5", "6et": "6",
            "5es": "5", "6es": "6"}


def build_xy(traces):
    X = np.array([extract(t) for t in traces])
    y = np.array([LABEL_OF.get(t["actor"], t["actor"]) for t in traces])
    return X, y


def make_models(balanced=False):
    # Same model definitions as src/train.py, copied here so this script
    # does not need pandas, which src/train.py uses for CSV writing.
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier, VotingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cw = "balanced" if balanced else None
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, class_weight=cw))
    rf = RandomForestClassifier(
        n_estimators=300, random_state=0, n_jobs=-1,
        class_weight="balanced_subsample" if balanced else None)
    hgb = HistGradientBoostingClassifier(random_state=0, class_weight=cw)
    ensemble = VotingClassifier(
        estimators=[("lr", make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=1000, class_weight=cw))),
                    ("rf", RandomForestClassifier(
                        n_estimators=300, random_state=0, n_jobs=-1,
                        class_weight="balanced_subsample" if balanced
                        else None)),
                    ("hgb", HistGradientBoostingClassifier(
                        random_state=0, class_weight=cw))],
        voting="soft")
    return {"logistic_regression": lr, "random_forest": rf,
            "hist_gradient_boosting": hgb, "soft_voting_ensemble": ensemble}

CONDITIONS = {
    "B0_timing_lr_standard": ("standard", "timing_only",
                              "logistic_regression"),
    "B1_behaviour_rf_standard": ("standard", "behaviour_only",
                                 "random_forest"),
    "B2_combined_lr_standard": ("standard", "combined_original",
                                "logistic_regression"),
    "B3_combined_rf_standard": ("standard", "combined_original",
                                "random_forest"),
    "P1_combined_robust_lr_standard": ("standard", "combined_robust",
                                       "logistic_regression"),
    "P2_combined_lr_adversarial": ("adversarial", "combined_original",
                                   "logistic_regression"),
    "P3_behaviour_robust_ensemble_adversarial":
        ("adversarial", "behaviour_plus_robust", "soft_voting_ensemble"),
    "P4_combined_robust_lr_adversarial": ("adversarial", "combined_robust",
                                          "logistic_regression"),
    "P5_combined_robust_rf_adversarial": ("adversarial", "combined_robust",
                                          "random_forest"),
    "P6_combined_robust_ensemble_adversarial":
        ("adversarial", "combined_robust", "soft_voting_ensemble"),
    "P7_combined_robust_hgb_adversarial": ("adversarial", "combined_robust",
                                           "hist_gradient_boosting"),
}


def mcnemar_exact(a_correct, b_correct):
    a_only = int(np.sum(a_correct & ~b_correct))
    b_only = int(np.sum(b_correct & ~a_correct))
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1))
        p = min(1.0, 2.0 * tail)
    return {"a_only_correct": a_only, "b_only_correct": b_only,
            "n_discordant": n, "exact_p": p}


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["exact_p"])
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (len(rows) - rank) * rows[idx]["exact_p"])
        running = max(running, adj)
        rows[idx]["holm_p"] = running
    return rows


def seed_ci(mean, std, n_seeds=5):
    half = 1.96 * std / math.sqrt(n_seeds)
    return [max(0.0, mean - half), min(1.0, mean + half)]


def main():
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    rows = []
    for regime, feature_sets in metrics["models"].items():
        for fs_name, models in feature_sets.items():
            for model_name, vals in models.items():
                rows.append({
                    "regime": regime, "feature_set": fs_name,
                    "model": model_name,
                    "accuracy_mean": vals["accuracy_mean"],
                    "accuracy_std": vals["accuracy_std"],
                    "accuracy_seed_ci95": seed_ci(vals["accuracy_mean"],
                                                  vals["accuracy_std"]),
                    "macro_f1_mean": vals["macro_f1_mean"],
                    "evasive_accuracy_mean":
                        vals["evasive_accuracy_mean"],
                    "evasive_accuracy_std": vals["evasive_accuracy_std"],
                    "evasive_seed_ci95": seed_ci(
                        vals["evasive_accuracy_mean"],
                        vals["evasive_accuracy_std"]),
                    "strong_evasive_accuracy_mean":
                        vals["strong_evasive_accuracy_mean"],
                    "strong_evasive_accuracy_std":
                        vals["strong_evasive_accuracy_std"],
                    "strong_seed_ci95": seed_ci(
                        vals["strong_evasive_accuracy_mean"],
                        vals["strong_evasive_accuracy_std"]),
                })
    rows.sort(key=lambda r: -r["evasive_accuracy_mean"])
    with open(ROOT / "results/model_comparison.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "regime", "feature_set", "model", "accuracy_mean",
            "accuracy_std", "macro_f1_mean", "evasive_accuracy_mean",
            "evasive_accuracy_std", "strong_evasive_accuracy_mean",
            "strong_evasive_accuracy_std"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    # Retrain named conditions on split seed 0 for latency and paired tests.
    t0 = time.perf_counter()
    traces = simulate_dataset(600, CLASSES, seed=42)
    evasive = simulate_dataset(300, ["5e", "6e"], seed=123)
    evasive_train = simulate_dataset(300, ["5et", "6et"], seed=999)
    strong = simulate_dataset(300, ["5es", "6es"], seed=2024)
    simulate_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    X, y = build_xy(traces)
    X_ev, y_ev = build_xy(evasive)
    X_evt, y_evt = build_xy(evasive_train)
    X_st, y_st = build_xy(strong)
    feature_s = time.perf_counter() - t0
    n_traces = len(traces) + len(evasive) + len(evasive_train) + len(strong)

    def idx(names):
        return [ALL_FEATURES.index(f) for f in names]

    feature_sets = {
        "timing_only": idx(TIMING_FEATURES),
        "behaviour_only": idx(BEHAVIOUR_FEATURES),
        "combined_original": idx(ORIGINAL_FEATURES),
        "behaviour_plus_robust": idx(BEHAVIOUR_FEATURES + ROBUST_FEATURES),
        "combined_robust": idx(ALL_FEATURES),
    }
    feature_counts = {k: len(v) for k, v in feature_sets.items()}

    conditions = {}
    correct = {"evasive": {}, "strong_evasive": {}}
    predictions = {}
    for name, (regime, fs_name, model_name) in CONDITIONS.items():
        cols = feature_sets[fs_name]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X[:, cols], y, test_size=0.25, stratify=y, random_state=0)
        if regime == "adversarial":
            X_tr = np.vstack([X_tr, X_evt[:, cols]])
            y_tr = np.concatenate([y_tr, y_evt])
        model = make_models(balanced=(regime == "adversarial"))[model_name]
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        entry = {"regime": regime, "feature_set": fs_name,
                 "model": model_name, "n_features": len(cols),
                 "n_train": int(len(y_tr)), "fit_s": fit_s}
        for split_name, X_part, y_part in [
                ("normal_test", X_te, y_te),
                ("evasive", X_ev[:, cols], y_ev),
                ("strong_evasive", X_st[:, cols], y_st)]:
            t0 = time.perf_counter()
            pred = model.predict(X_part)
            predict_s = time.perf_counter() - t0
            entry[split_name] = {
                "n": int(len(y_part)),
                "accuracy": float(accuracy_score(y_part, pred)),
                "correct": int(np.sum(pred == y_part)),
                "predict_s_total": predict_s,
                "predict_ms_per_trace": 1000.0 * predict_s / len(y_part),
                "confusion_matrix_rows_true_5_6_or_4_5_6":
                    confusion_matrix(y_part, pred,
                                     labels=sorted(set(y_part))).tolist(),
                "labels": sorted(set(y_part)),
            }
            if split_name in correct:
                correct[split_name][name] = (pred == y_part)
                predictions[(split_name, name)] = pred
        conditions[name] = entry
        print(name, "normal %.3f" % entry["normal_test"]["accuracy"],
              "evasive %.3f" % entry["evasive"]["accuracy"],
              "strong %.3f" % entry["strong_evasive"]["accuracy"],
              "fit %.2fs" % fit_s,
              "predict %.3f ms/trace"
              % entry["evasive"]["predict_ms_per_trace"])

    best = "P4_combined_robust_lr_adversarial"
    paired = {}
    for split_name in ["evasive", "strong_evasive"]:
        rows_paired = []
        for name in CONDITIONS:
            if name == best:
                continue
            row = {"pair": f"{best}_vs_{name}", "a": best, "b": name,
                   "n_paired": int(len(correct[split_name][best]))}
            row.update(mcnemar_exact(correct[split_name][best],
                                     correct[split_name][name]))
            rows_paired.append(row)
        paired[split_name] = holm(rows_paired)

    stats = {
        "scope": "All data simulated. Five seed table from "
                 "results/metrics.json: 1800 normal traces, 450 test "
                 "traces per split seed, 600 evasive test traces, 600 "
                 "strong evasive traces. Latency and paired tests retrain "
                 "11 named conditions on split seed 0 with simulator "
                 "seeds 42, 123, 999 and 2024, matching src/train.py.",
        "feature_counts": feature_counts,
        "simulation_and_feature_cost": {
            "simulate_s_for_3600_traces": simulate_s,
            "feature_extract_s_for_3600_traces": feature_s,
            "feature_extract_ms_per_trace": 1000.0 * feature_s / n_traces,
            "n_traces": n_traces,
        },
        "five_seed_model_comparison": rows,
        "seed0_conditions": conditions,
        "paired_mcnemar_vs_P4_holm": paired,
        "calibration_check": metrics["calibration_check"],
        "dataset": metrics["dataset"],
    }
    (ROOT / "results/headline_stats.json").write_text(
        json.dumps(stats, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(CONDITIONS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(names))
    axes[0].bar(x - 0.2,
                [conditions[n]["evasive"]["accuracy"] for n in names],
                0.4, label="evasive, 600 simulated traces")
    axes[0].bar(x + 0.2,
                [conditions[n]["strong_evasive"]["accuracy"] for n in names],
                0.4, label="strong evasive, 600 simulated traces")
    axes[0].set_xticks(x, names, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("accuracy, split seed 0")
    axes[0].legend(fontsize=8)
    axes[1].barh(names,
                 [conditions[n]["evasive"]["predict_ms_per_trace"]
                  for n in names], color="#44546a")
    axes[1].set_xlabel("predict milliseconds per trace, CPU")
    fig.suptitle("Agent attribution conditions, simulated data only")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/model_comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
