"""Train the default PPO for longer on a few seeds and evaluate it like the main experiment.

Same evaluation as ``run_multiseed`` (``src.multiseed.evaluate_episodes``: 30 deterministic
episodes, 5,000-step cap, pipes passed), default SB3 hyperparameters; only the training budget
differs (1.5M instead of 300k steps).  Not a tuning experiment.  Usage::

    python -m scripts.run_longtrain --seeds 3 --steps 1500000 --episodes 30 --workers 3
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.run_multiseed import _ppo

EVAL_SEED = 777


def _job(args):
    seed, steps, episodes = args
    from src.agent import DEFAULT_HYPERPARAMS
    from src.multiseed import evaluate_episodes

    params = {k: v for k, v in DEFAULT_HYPERPARAMS.items() if k != "policy"}
    model = _ppo(params, seed=seed)
    model.learn(steps)
    eps = evaluate_episodes(model, episodes, seed=EVAL_SEED)
    sc = [e["score"] for e in eps]
    return {"seed": seed, "train_steps": steps, "mean_score": float(np.mean(sc)),
            "median_score": float(np.median(sc)), "max_score": int(max(sc)), "episode_scores": sc}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("experiments/long_training.json"))
    a = ap.parse_args(argv)
    jobs = [(s, a.steps, a.episodes) for s in range(a.seeds)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        runs = sorted(pool.map(_job, jobs), key=lambda r: r["seed"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"config": "default PPO hyperparameters", "eval_seed": EVAL_SEED,
                                 "runs": runs}, indent=1))
    for r in runs:
        print(r["seed"], round(r["mean_score"], 1), r["median_score"], r["max_score"])


if __name__ == "__main__":
    main()
