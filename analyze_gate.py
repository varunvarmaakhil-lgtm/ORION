"""Compare confidence-gated STOP runs with the ungated runs (same checkpoints).

Ungated:  results/episodes/<method>_s<seed>.csv
Gated:    results/episodes_gate/<method>_s<seed>_<signal><thr>.csv
Output:   results/gate_analysis.md
"""
import csv
import glob
import os
import re
import sys
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy import stats
except ImportError:  # pragma: no cover
    stats = None

DEFAULTS = [
    "results/episodes",
    "results/episodes_gate",
    "results/gate_analysis.md",
]
UNGATED, GATED, OUT = sys.argv[1:4] if len(sys.argv) == 4 else DEFAULTS


def episode_stats(path: str) -> Dict[str, float]:
    succ, spl, dist, stops, gated = [], [], [], [], 0
    with open(path) as fh:
        for row in csv.DictReader(fh):
            if row["gated"] in ("1", "True", "true"):
                gated += 1
            if row["done"] == "1":
                succ.append(float(row["success"]))
                spl.append(float(row["spl"]))
                dist.append(float(row["dist_after"]))
                stops.append(1.0 if row["action"] == "0" else 0.0)
    n = max(len(succ), 1)
    return {
        "episodes": float(len(succ)),
        "success": float(np.mean(succ)) if succ else float("nan"),
        "spl": float(np.mean(spl)) if spl else float("nan"),
        "dist": float(np.mean(dist)) if dist else float("nan"),
        "timeout": 1.0 - float(np.mean(stops)) if stops else float("nan"),
        "blocked_per_ep": gated / n,
    }


def paired_p(diffs: List[float]) -> str:
    if stats is None or len(diffs) < 2 or np.std(diffs) == 0:
        return "n/a"
    return "%.3f" % stats.ttest_1samp(diffs, 0.0).pvalue


def main() -> None:
    pat = re.compile(r"^(ppo|orion)_s(\d+)_(head|value)([0-9.]+)\.csv$")
    groups: Dict[Tuple[str, str, str], List[Tuple[int, Dict, Dict]]] = {}
    for path in sorted(glob.glob(GATED + "/*.csv")):
        m = pat.match(os.path.basename(path))
        if not m:
            continue
        method, seed, signal, thr = (
            m.group(1),
            int(m.group(2)),
            m.group(3),
            m.group(4),
        )
        base = "%s/%s_s%d.csv" % (UNGATED, method, seed)
        if not os.path.exists(base):
            continue
        gst = episode_stats(path)
        if gst["episodes"] < 100:
            continue  # still running
        groups.setdefault((method, signal, thr), []).append(
            (seed, episode_stats(base), gst)
        )

    lines = [
        "# Confidence-gated STOP: online results (" + GATED + ", ckpt.9)",
        "",
    ]
    lines.append(
        "Each gated run uses the same checkpoint as its ungated run. "
        "Delta = gated minus ungated, paired by seed; p = paired t-test over seeds."
    )
    lines.append("")
    lines.append(
        "| Method | Gate | Seeds | Success (ungated -> gated) | Delta success | p "
        "| SPL delta | Dist delta (m) | Timeouts (ungated -> gated) | Blocked STOPs / ep |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    per_seed = []
    for (method, signal, thr), items in sorted(groups.items()):
        items.sort()
        b = {k: [x[1][k] for x in items] for k in items[0][1]}
        g = {k: [x[2][k] for x in items] for k in items[0][2]}
        ds = [gg - bb for gg, bb in zip(g["success"], b["success"])]
        dspl = [gg - bb for gg, bb in zip(g["spl"], b["spl"])]
        dd = [gg - bb for gg, bb in zip(g["dist"], b["dist"])]
        label = "ORION head" if signal == "head" else "critic value"
        lines.append(
            "| %s | %s < %s | %d | %.3f -> %.3f | %+.3f +/- %.3f | %s | %+.3f | %+.3f "
            "| %.3f -> %.3f | %.2f |"
            % (
                "PPO + ORION" if method == "orion" else "PPO",
                label,
                thr,
                len(items),
                np.mean(b["success"]),
                np.mean(g["success"]),
                np.mean(ds),
                np.std(ds, ddof=1) if len(ds) > 1 else 0.0,
                paired_p(ds),
                np.mean(dspl),
                np.mean(dd),
                np.mean(b["timeout"]),
                np.mean(g["timeout"]),
                np.mean(g["blocked_per_ep"]),
            )
        )
        for seed, bb, gg in items:
            per_seed.append(
                "| %s_s%d | %s %s | %.2f | %.2f | %+.2f | %.2f |"
                % (
                    method,
                    seed,
                    signal,
                    thr,
                    bb["success"],
                    gg["success"],
                    gg["success"] - bb["success"],
                    gg["blocked_per_ep"],
                )
            )
    lines += ["", "## Per seed", ""]
    lines.append("| Run | Gate | Ungated | Gated | Delta | Blocked / ep |")
    lines.append("|---|---|---|---|---|---|")
    lines += per_seed
    lines += [
        "",
        "Note: the gate changes the random action sampling after the first blocked "
        "STOP, so part of each per-seed delta is sampling noise. Read the mean over "
        "seeds and its p-value, not single seeds.",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w") as fh:
        fh.write(text)
    print(text)
    print("Wrote " + OUT)


if __name__ == "__main__":
    main()
