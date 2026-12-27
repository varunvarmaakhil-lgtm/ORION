#!/usr/bin/env python3
"""ORION episode analysis: failure breakdown, success-head calibration, STOP quality.

Reads results/episodes/<run>.csv (written by orion_detailed_evaluator.py) and writes:
  results/episode_analysis.md       all tables
  results/episode_summary.csv       one row per episode
  results/failure_breakdown.png     stacked bars, PPO vs ORION
  results/stop_confidence.png       P(success) at the STOP action, success vs failure
  results/reliability.png           calibration of the ORION success head

Usage (from ~/habitat-lab):  python analyze_episodes.py
"""

import csv
import glob
import os
import statistics as st
from collections import defaultdict
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EP_DIR = "results/episodes"
OUT = "results"
SUCCESS_RADIUS = 0.2
NEAR_RADIUS = 1.0
STOP = 0
METHODS = {"ppo": "PPO (baseline)", "orion": "PPO + ORION"}
COLORS = {"ppo": "#6b7280", "orion": "#2563eb"}
CATS = [
    ("success", "Success"),
    ("missed_stop", "Reached goal zone, ended outside"),
    ("stop_near", "Stopped near (0.2-1 m), never reached"),
    ("stop_far", "Stopped far (>1 m)"),
    ("timeout", "Timed out, never reached"),
]


def method_of(run):
    return run.split("_s")[0]


def load_episodes():
    """Return list of per-episode dicts."""
    episodes = []
    for path in sorted(glob.glob(os.path.join(EP_DIR, "*_s*.csv"))):
        steps: Dict[tuple, List[dict]] = defaultdict(list)
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["scene"], row["episode"])
                steps[key].append(row)
                if row["done"] == "1":
                    run = row["run"]
                    rows = steps.pop(key)
                    episodes.append(summarise(run, key, rows))
    return episodes


def summarise(run, key, rows):
    dists = [float(r["dist_after"]) for r in rows]
    probs = [float(r["p_success"]) for r in rows]
    values = [float(r["value"]) for r in rows]
    last = rows[-1]
    success = int(float(last["success"] or 0))
    final_d = dists[-1]
    min_d = min(dists)
    called_stop = int(last["action"]) == STOP
    if success:
        cat = "success"
    elif min_d <= SUCCESS_RADIUS:
        cat = "missed_stop"
    elif called_stop and final_d <= NEAR_RADIUS:
        cat = "stop_near"
    elif called_stop:
        cat = "stop_far"
    else:
        cat = "timeout"
    return {
        "run": run,
        "method": method_of(run),
        "scene": key[0],
        "episode": key[1],
        "steps": len(rows),
        "success": success,
        "spl": float(last["spl"] or 0),
        "final_dist": final_d,
        "min_dist": min_d,
        "called_stop": int(called_stop),
        "category": cat,
        "gated_steps": sum(int(r["gated"]) for r in rows),
        "probs": probs,
        "values": values,
    }


def auroc(scores, labels):
    """Area under the ROC curve via the rank-sum statistic (ties averaged)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float(
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    )


def ece(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def at_fraction(seq, frac):
    """Value at a fraction of the episode, using only steps before the last one."""
    usable = seq[:-1] if len(seq) > 1 else seq
    return usable[min(int(frac * len(usable)), len(usable) - 1)]


def mean_sd(xs):
    xs = [x for x in xs if not np.isnan(x)]
    if not xs:
        return "n/a"
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return "%.3f +/- %.3f" % (st.mean(xs), sd)


def main():
    episodes = load_episodes()
    if not episodes:
        raise SystemExit("No episodes found in " + EP_DIR)
    runs = sorted({e["run"] for e in episodes})
    by_run: Dict[str, List[dict]] = defaultdict(list)
    for e in episodes:
        by_run[e["run"]].append(e)

    with open(os.path.join(OUT, "episode_summary.csv"), "w", newline="") as fh:
        cols = [k for k in episodes[0] if k not in ("probs", "values")]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(episodes)

    L = ["# ORION episode analysis (held-out val, ckpt.9)", ""]
    L.append(
        "Runs: %d, episodes: %d. Success radius %.1f m."
        % (len(runs), len(episodes), SUCCESS_RADIUS)
    )
    L.append("")

    # 1. Failure breakdown: fraction of episodes per category, mean +/- std across seeds
    L += [
        "## 1. Where episodes end (share of episodes, mean +/- std across seeds)",
        "",
    ]
    L += [
        "| Outcome | " + " | ".join(METHODS.values()) + " |",
        "|---|---|---|",
    ]
    shares: Dict[str, Dict[str, List[float]]] = {
        m: defaultdict(list) for m in METHODS
    }
    for run in runs:
        eps = by_run[run]
        for c, _ in CATS:
            shares[method_of(run)][c].append(
                sum(e["category"] == c for e in eps) / len(eps)
            )
    for c, label in CATS:
        L.append(
            "| %s | %s |"
            % (label, " | ".join(mean_sd(shares[m][c]) for m in METHODS))
        )
    L.append("")
    L.append("Failures only (share of failed episodes, pooled over seeds):")
    L.append("")
    L += [
        "| Failure type | " + " | ".join(METHODS.values()) + " |",
        "|---|---|---|",
    ]
    for c, label in CATS[1:]:
        cells = []
        for m in METHODS:
            fails = [
                e for e in episodes if e["method"] == m and not e["success"]
            ]
            cells.append(
                "%.1f%% (%d)"
                % (
                    100
                    * sum(e["category"] == c for e in fails)
                    / max(len(fails), 1),
                    sum(e["category"] == c for e in fails),
                )
            )
        L.append("| %s | %s |" % (label, " | ".join(cells)))
    L.append("")

    # 2. STOP quality: P(success) / value at the moment STOP is called
    L += ["## 2. When the agent calls STOP", ""]
    L += [
        "| Measure | " + " | ".join(METHODS.values()) + " |",
        "|---|---|---|",
    ]
    stop_eps = {
        m: [e for e in episodes if e["method"] == m and e["called_stop"]]
        for m in METHODS
    }
    row = []
    for m in METHODS:
        eps = stop_eps[m]
        row.append(
            "%.1f%%"
            % (100 * sum(e["success"] for e in eps) / max(len(eps), 1))
        )
    L.append("| STOPs that succeed | %s |" % " | ".join(row))
    row = []
    for m in METHODS:
        row.append(
            "%.3f"
            % auroc(
                [e["values"][-1] for e in stop_eps[m]],
                [e["success"] for e in stop_eps[m]],
            )
        )
    L.append(
        "| AUROC of critic value at STOP (success vs failure) | %s |"
        % " | ".join(row)
    )
    orion_stop = stop_eps["orion"]
    L.append(
        "| AUROC of ORION P(success) at STOP | n/a | %.3f |"
        % auroc(
            [e["probs"][-1] for e in orion_stop],
            [e["success"] for e in orion_stop],
        )
    )
    L.append("")
    L.append(
        "AUROC 0.5 = no better than chance at telling good STOPs from bad ones; 1.0 = perfect."
    )
    L.append("")

    # 3. Offline gate trade-off (ORION head): which STOPs a threshold would block
    L += ["## 3. Offline gate preview (ORION head, STOP actions only)", ""]
    L.append(
        "If STOP were blocked when P(success) < threshold: share of failed STOPs blocked"
    )
    L.append(
        "(good) vs share of successful STOPs blocked (bad). Online results can differ,"
    )
    L.append("because a blocked agent keeps moving and may stop again later.")
    L.append("")
    L += [
        "| Threshold | Failed STOPs blocked | Successful STOPs blocked |",
        "|---|---|---|",
    ]
    fail_p = [e["probs"][-1] for e in orion_stop if not e["success"]]
    succ_p = [e["probs"][-1] for e in orion_stop if e["success"]]
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        fb = (
            100 * np.mean([p < thr for p in fail_p])
            if fail_p
            else float("nan")
        )
        sb = (
            100 * np.mean([p < thr for p in succ_p])
            if succ_p
            else float("nan")
        )
        L.append("| %.1f | %.1f%% | %.1f%% |" % (thr, fb, sb))
    L.append("")

    # 4. Does the head predict the episode outcome? (ORION runs)
    L += [
        "## 4. Does the success head predict the episode outcome? (ORION runs)",
        "",
    ]
    L += [
        "| Point in episode | AUROC head | AUROC critic | ECE head | Brier head |",
        "|---|---|---|---|---|",
    ]
    orion_eps = [e for e in episodes if e["method"] == "orion"]
    labels = [e["success"] for e in orion_eps]
    for frac, name in (
        (0.0, "first step"),
        (0.25, "25%"),
        (0.5, "50%"),
        (0.75, "75%"),
        (1.0, "last step before end"),
    ):
        ph = [at_fraction(e["probs"], frac) for e in orion_eps]
        pv = [at_fraction(e["values"], frac) for e in orion_eps]
        brier = (
            float(np.mean((np.asarray(ph) - np.asarray(labels)) ** 2))
            if ph
            else float("nan")
        )
        L.append(
            "| %s | %.3f | %.3f | %.3f | %.3f |"
            % (
                name,
                auroc(ph, labels),
                auroc(pv, labels),
                ece(ph, labels),
                brier,
            )
        )
    L.append("")
    L.append(
        "ECE = expected calibration error (0 = predicted probabilities match observed rates)."
    )
    L.append("")

    text = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "episode_analysis.md"), "w") as fh:
        fh.write(text)
    print(text)

    # Plots
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cat_colors = ["#16a34a", "#f59e0b", "#fb923c", "#dc2626", "#9ca3af"]
    for i, m in enumerate(METHODS):
        left = 0.0
        for (c, label), col in zip(CATS, cat_colors):
            v = st.mean(shares[m][c]) if shares[m][c] else 0.0
            ax.barh(
                i, v, left=left, color=col, label=label if i == 0 else None
            )
            left += v
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels(["PPO", "ORION"])
    ax.set_xlabel("Share of episodes (mean over seeds)")
    ax.set_xlim(0, 1)
    ax.legend(
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
    )
    ax.set_title("How episodes end", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "failure_breakdown.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.linspace(0, 1, 21)
    ax.hist(
        succ_p,
        bins=bins,
        alpha=0.6,
        color="#16a34a",
        label="STOP that succeeded",
    )
    ax.hist(
        fail_p, bins=bins, alpha=0.6, color="#dc2626", label="STOP that failed"
    )
    ax.set_xlabel("ORION P(success) at the STOP action")
    ax.set_ylabel("Episodes")
    ax.set_title(
        "Can the success head tell good STOPs from bad ones?", fontsize=10
    )
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "stop_confidence.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", linewidth=1)
    for frac, style in ((0.25, "o-"), (0.75, "s-")):
        p_arr = np.array([at_fraction(e["probs"], frac) for e in orion_eps])
        yy = np.array(labels, dtype=float)
        idx = np.minimum((p_arr * 10).astype(int), 9)
        xs, ys = [], []
        for b in range(10):
            mask = idx == b
            if mask.sum() >= 5:
                xs.append(p_arr[mask].mean())
                ys.append(yy[mask].mean())
        ax.plot(
            xs,
            ys,
            style,
            color="#2563eb",
            alpha=0.5 if frac == 0.25 else 1.0,
            label="%d%% through episode" % int(frac * 100),
        )
    ax.set_xlabel("Predicted P(success)")
    ax.set_ylabel("Observed success rate")
    ax.set_title("Success-head calibration (ORION)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "reliability.png"), dpi=160)
    plt.close(fig)

    print(
        "Wrote episode_analysis.md, episode_summary.csv, failure_breakdown.png, "
        "stop_confidence.png, reliability.png in results/"
    )


if __name__ == "__main__":
    main()
