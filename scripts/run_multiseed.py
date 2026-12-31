"""Tune once with Optuna, then train default vs tuned PPO on many independent seeds.

Resumable: ``tuning.json`` and the finished runs in ``runs.jsonl`` are reused on
restart.  ``experiments/`` holds the published results, so pass ``--out`` with a
new directory to repeat the experiment from scratch.  Usage::

    python -m scripts.run_multiseed --trials 40 --tune-steps 150000 \
        --seeds 20 --steps 300000 --episodes 30 --workers 3 --out results/rerun
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
OUT = Path("experiments")


def _ppo(params: dict, seed: int):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from src.environment import make_env

    torch.set_num_threads(1)
    env = DummyVecEnv([lambda: make_env(seed=seed, record_stats=False)])
    return PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **params)


def tune(trials: int, steps: int, eval_eps: int, seed: int = 42) -> dict:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    from src.multiseed import evaluate_episodes
    from src.optimization import _sample_ppo_params

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    chunk = steps // 3

    def objective(trial):
        params = _sample_ppo_params(trial)
        model = _ppo(params, seed=10_000 + trial.number)
        for i in range(1, 4):
            model.learn(chunk, reset_num_timesteps=False)
            score = float(np.mean([r["score"] for r in
                          evaluate_episodes(model, eval_eps, seed=50_000 + trial.number)]))
            trial.report(score, i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return score

    study = optuna.create_study(direction="maximize", sampler=TPESampler(n_startup_trials=8, seed=seed),
                                pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    t0 = time.time()
    study.optimize(objective, n_trials=trials)
    best = study.best_trial
    info = {"best_params": best.params, "best_value_pipes": best.value, "best_trial": best.number,
            "n_trials": trials, "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
            "tune_steps": steps, "eval_episodes": eval_eps, "seconds": time.time() - t0,
            "history": [{"trial": t.number, "value": t.value, "state": t.state.name} for t in study.trials]}
    return info


def _job(args):
    name, params, seed, steps, episodes = args
    from src.multiseed import evaluate_episodes
    t0 = time.time()
    model = _ppo(params, seed=seed)
    model.learn(steps)
    eps = evaluate_episodes(model, episodes, seed=1_000_000 + seed * 100)
    return {"config": name, "seed": seed, "train_steps": steps,
            "mean_score": float(np.mean([e["score"] for e in eps])),
            "median_score": float(np.median([e["score"] for e in eps])),
            "mean_shaped_return": float(np.mean([e["shaped_return"] for e in eps])),
            "mean_steps": float(np.mean([e["steps"] for e in eps])),
            "frac_truncated": float(np.mean([e["truncated"] for e in eps])),
            "episode_scores": [e["score"] for e in eps], "seconds": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-steps", type=int, default=150_000)
    ap.add_argument("--tune-eval-episodes", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT,
                    help="directory for the results; existing files in it are resumed (default: %(default)s)")
    a = ap.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    from src.agent import DEFAULT_HYPERPARAMS

    default = {k: v for k, v in DEFAULT_HYPERPARAMS.items() if k != "policy"}
    tuned_path = out / "tuning.json"
    if tuned_path.exists():
        tuning = json.loads(tuned_path.read_text())
    else:
        tuning = tune(a.trials, a.tune_steps, a.tune_eval_episodes)
        tuned_path.write_text(json.dumps(tuning, indent=1))
    print("best pipes in tuning:", tuning["best_value_pipes"], tuning["best_params"], flush=True)
    tuned = {**default, **tuning["best_params"]}

    runs_path = out / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line); done.add((r["config"], r["seed"]))
    jobs = [(n, p, s, a.steps, a.episodes) for s in range(a.seeds)
            for n, p in (("default", default), ("tuned", tuned)) if (n, s) not in done]
    print(f"{len(jobs)} runs to do", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool, runs_path.open("a") as f:
        for r in pool.imap_unordered(_job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["config"], r["seed"], round(r["mean_score"], 1), round(r["seconds"]), "s", flush=True)
    (out / "config.json").write_text(json.dumps({"default": default, "tuned": tuned, "seeds": a.seeds,
        "train_steps": a.steps, "eval_episodes": a.episodes}, indent=1))


if __name__ == "__main__":
    main()
