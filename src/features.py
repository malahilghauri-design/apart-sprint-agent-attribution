"""Feature extraction from one simulated trace.

Three feature groups:
- TIMING_FEATURES: raw gap statistics. Strong on normal traces,
  brittle when an actor changes its timing on purpose.
- BEHAVIOUR_FEATURES: what the agent does, not when. Weaker on
  normal traces, survives timing evasion.
- ROBUST_FEATURES: added to resist evasion. Action sequence patterns,
  transition structure, retry-like repeats, response-length shape,
  inbound-message pattern, and gap-shape statistics that use ranks
  and ratios instead of raw seconds, so adding delays or running on
  a timer changes them far less than raw gap means.
"""
import numpy as np

TIMING_FEATURES = [
    "gap_mean", "gap_median", "gap_std", "gap_cv", "gap_p90",
    "burst_frac", "inbound_gap_mean", "inbound_gap_ratio",
    "gap_autocorr", "start_hour_sin", "start_hour_cos",
]
BEHAVIOUR_FEATURES = [
    "action_entropy", "transition_entropy", "repeat_bigram_rate",
    "tool_diversity", "message_frac", "resp_len_mean", "resp_len_cv",
    "inbound_frac", "n_actions",
]
ROBUST_FEATURES = [
    # Action mix (message_frac is already a behaviour feature).
    "read_frac", "search_frac", "write_frac", "exec_frac", "wait_frac",
    "side_effect_frac", "info_gather_frac",
    # Sequence structure: order of actions, unchanged by delays.
    "self_transition_rate", "action_switch_rate",
    "unique_bigram_ratio", "repeat_trigram_rate",
    "conditional_transition_entropy",
    "exec_after_write_rate", "write_after_info_rate",
    "exec_repeat_rate", "write_repeat_rate",
    # Response-length shape (ratios, not raw characters).
    "resp_len_p90_ratio", "resp_len_iqr_ratio", "resp_len_autocorr",
    # Inbound-message pattern in action counts, not seconds.
    "inbound_spacing_mean", "inbound_spacing_cv",
    "actions_after_inbound_frac",
    # Gap shape: ranks and ratios survive added delays and timers.
    "log_gap_std", "gap_iqr_ratio", "gap_p90_p10_ratio",
    "gap_rank_autocorr", "gap_direction_change_rate",
    "relative_burst_frac", "below_median_run_frac",
]
ALL_FEATURES = TIMING_FEATURES + BEHAVIOUR_FEATURES + ROBUST_FEATURES
# Original combined set, kept so before/after results stay comparable.
ORIGINAL_FEATURES = TIMING_FEATURES + BEHAVIOUR_FEATURES


def _entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _safe_ratio(a, b):
    return float(a / b) if b else 0.0


def _autocorr(x):
    if len(x) > 2 and np.std(x) > 0:
        return float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return 0.0


def _ranks(x):
    order = np.argsort(np.argsort(x))
    return order.astype(float)


def extract(trace):
    gaps, actions = trace["gaps"], trace["actions"]
    inbound, resp = trace["inbound"], trace["resp_len"]
    n = len(gaps)
    inbound_gaps = gaps[inbound]
    inbound_mean = float(inbound_gaps.mean()) if len(inbound_gaps) else 0.0
    gap_mean = float(gaps.mean())
    action_counts = np.bincount(actions, minlength=6).astype(float)
    bigrams = list(zip(actions[:-1], actions[1:]))
    bigram_counts = {}
    for b in bigrams:
        bigram_counts[b] = bigram_counts.get(b, 0) + 1
    bc = np.array(list(bigram_counts.values()), dtype=float)
    hour = trace["start_hour"]

    # --- robust features ---
    frac = action_counts / n
    prev, nxt = actions[:-1], actions[1:]
    # Conditional entropy H(next action | previous action).
    cond_entropy = 0.0
    for a in range(6):
        mask = prev == a
        if mask.sum() > 0:
            cond_entropy += (mask.mean()
                             * _entropy(np.bincount(nxt[mask], minlength=6)
                                        .astype(float)))
    trigrams = list(zip(actions[:-2], actions[1:-1], actions[2:]))
    resp_median = float(np.median(resp))
    resp_q25, resp_q75 = np.percentile(resp, [25, 75])
    inbound_idx = np.flatnonzero(inbound)
    if len(inbound_idx) > 1:
        spacing = np.diff(inbound_idx).astype(float)
        spacing_mean = float(spacing.mean())
        spacing_cv = _safe_ratio(spacing.std(), spacing_mean)
    else:
        spacing_mean, spacing_cv = float(n), 0.0
    after_inbound = np.zeros(n, dtype=bool)
    for i in inbound_idx:
        after_inbound[i:i + 3] = True
    gap_median = float(np.median(gaps))
    gap_q25, gap_q75 = np.percentile(gaps, [25, 75])
    gap_p10, gap_p90 = np.percentile(gaps, [10, 90])
    below = gaps < gap_median
    longest_run, run = 0, 0
    for b in below:
        run = run + 1 if b else 0
        longest_run = max(longest_run, run)

    feats = {
        "gap_mean": gap_mean,
        "gap_median": gap_median,
        "gap_std": float(gaps.std()),
        "gap_cv": _safe_ratio(gaps.std(), gap_mean),
        "gap_p90": float(gap_p90),
        "burst_frac": float((gaps < 10).mean()),
        "inbound_gap_mean": inbound_mean,
        "inbound_gap_ratio": _safe_ratio(inbound_mean, gap_mean),
        "gap_autocorr": _autocorr(gaps),
        "start_hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "start_hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "action_entropy": _entropy(action_counts),
        "transition_entropy": _entropy(bc),
        "repeat_bigram_rate": float(1 - len(bigram_counts) / max(len(bigrams), 1)),
        "tool_diversity": float((action_counts > 0).sum() / 6),
        "message_frac": float(frac[4]),
        "resp_len_mean": float(resp.mean()),
        "resp_len_cv": _safe_ratio(resp.std(), resp.mean()),
        "inbound_frac": float(inbound.mean()),
        "n_actions": float(n),
        "read_frac": float(frac[0]),
        "search_frac": float(frac[1]),
        "write_frac": float(frac[2]),
        "exec_frac": float(frac[3]),
        "wait_frac": float(frac[5]),
        "side_effect_frac": float(frac[2] + frac[3]),
        "info_gather_frac": float(frac[0] + frac[1]),
        "self_transition_rate": float((prev == nxt).mean()),
        "action_switch_rate": float((prev != nxt).mean()),
        "unique_bigram_ratio": float(len(bigram_counts) / max(len(bigrams), 1)),
        "repeat_trigram_rate": float(1 - len(set(trigrams)) / max(len(trigrams), 1)),
        "conditional_transition_entropy": float(cond_entropy),
        "exec_after_write_rate": _safe_ratio(
            ((prev == 2) & (nxt == 3)).sum(), (prev == 2).sum()),
        "write_after_info_rate": _safe_ratio(
            (((prev == 0) | (prev == 1)) & (nxt == 2)).sum(),
            ((prev == 0) | (prev == 1)).sum()),
        "exec_repeat_rate": _safe_ratio(
            ((prev == 3) & (nxt == 3)).sum(), (prev == 3).sum()),
        "write_repeat_rate": _safe_ratio(
            ((prev == 2) & (nxt == 2)).sum(), (prev == 2).sum()),
        "resp_len_p90_ratio": _safe_ratio(np.percentile(resp, 90), resp_median),
        "resp_len_iqr_ratio": _safe_ratio(resp_q75 - resp_q25, resp_median),
        "resp_len_autocorr": _autocorr(resp),
        "inbound_spacing_mean": spacing_mean,
        "inbound_spacing_cv": float(spacing_cv),
        "actions_after_inbound_frac": float(after_inbound.mean()),
        "log_gap_std": float(np.std(np.log(gaps))),
        "gap_iqr_ratio": _safe_ratio(gap_q75 - gap_q25, gap_median),
        "gap_p90_p10_ratio": _safe_ratio(gap_p90, gap_p10),
        "gap_rank_autocorr": _autocorr(_ranks(gaps)),
        "gap_direction_change_rate": float(
            (np.diff(np.sign(np.diff(gaps))) != 0).mean()) if n > 2 else 0.0,
        "relative_burst_frac": float((gaps < 0.25 * gap_median).mean()),
        "below_median_run_frac": float(longest_run / n),
    }
    return [feats[name] for name in ALL_FEATURES]
