"""Summarise runs.jsonl: stats at the level of independent training runs + plots.

Reads ``experiments/`` and writes the figures to ``docs/`` by default.  With
``--out DIR`` everything is read from and written to ``DIR``.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.multiseed import compare_runs

OUT = Path("experiments"); DOCS = Path("docs")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT,
                    help="results directory written by run_multiseed (default: %(default)s)")
    out = ap.parse_args(argv).out
    plots = DOCS if out == OUT else out  # never overwrite the published figures with another run

    rows = [json.loads(l) for l in (out / "runs.jsonl").read_text().splitlines()]
    by = {c: sorted([r for r in rows if r["config"] == c], key=lambda r: r["seed"]) for c in ("default", "tuned")}
    res = {}
    for metric in ("mean_score", "mean_shaped_return", "mean_steps"):
        res[metric] = compare_runs([r[metric] for r in by["default"]], [r[metric] for r in by["tuned"]])
    res["frac_runs_truncated_default"] = float(np.mean([r["frac_truncated"] > 0 for r in by["default"]]))
    res["frac_runs_truncated_tuned"] = float(np.mean([r["frac_truncated"] > 0 for r in by["tuned"]]))
    (out / "summary.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = {"default": "#4c78a8", "tuned": "#f58518"}
    for i, (name, rs) in enumerate(by.items()):
        v = [r["mean_score"] for r in rs]
        ax[0].scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, c=cols[name], alpha=.8)
        ax[0].hlines(np.mean(v), i - .25, i + .25, colors="k")
    ax[0].set_xticks([0, 1], [f"default (n={len(by['default'])})", f"tuned (n={len(by['tuned'])})"])
    ax[0].set_ylabel("pipes passed per episode\n(mean of 30 episodes, one dot = one training run)")
    c = res["mean_score"]
    ax[0].set_title(f"Δ mean = {c['diff_mean']:+.2f} pipes, 95% CI [{c['diff_ci95'][0]:.2f}, {c['diff_ci95'][1]:.2f}], p = {c['p_value']:.2f}", fontsize=9)
    allv = {n: np.concatenate([r["episode_scores"] for r in rs]) for n, rs in by.items()}
    bins = np.arange(0, max(max(v) for v in allv.values()) + 2)
    for n, v in allv.items():
        ax[1].hist(v, bins=bins, alpha=.55, color=cols[n], label=n)
    ax[1].set_xlabel("pipes passed in an episode"); ax[1].set_ylabel("episodes (all runs pooled)"); ax[1].legend()
    ax[1].set_yscale("log")
    plt.tight_layout(); plt.savefig(plots / "multiseed_comparison.png", dpi=150)

    t = json.loads((out / "tuning.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    h = t["history"]
    ax.scatter([x["trial"] for x in h if x["state"] == "COMPLETE"], [x["value"] for x in h if x["state"] == "COMPLETE"], label="completed")
    ax.scatter([x["trial"] for x in h if x["state"] == "PRUNED"], [0]*sum(x["state"] == "PRUNED" for x in h), marker="x", c="gray", label="pruned")
    ax.set_xlabel("trial"); ax.set_ylabel("mean pipes (10 eval episodes)"); ax.legend(); plt.tight_layout()
    plt.savefig(plots / "optuna_history_multiseed.png", dpi=150)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
