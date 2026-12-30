"""
multiseed.py
============
Seed-level evaluation helpers for comparing PPO configurations.

The unit of replication is the **training run** (one independent seed), not
the evaluation episode: episodes of the same trained agent are strongly
correlated, so comparing two configurations needs several independent runs
each.  Every episode records three numbers:

- ``score``: pipes passed (the task metric, ``info["score"]``),
- ``shaped_return``: return under the shaped reward used for training,
- ``steps``: episode length (capped by ``DEFAULT_MAX_STEPS``).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from src.environment import make_env


def evaluate_episodes(model, n_episodes: int, seed: int, deterministic: bool = True) -> list[dict]:
    """Play ``n_episodes`` full episodes and return per-episode metrics."""
    env = make_env(seed=seed, record_stats=False)
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        shaped, steps, done = 0.0, 0, False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
            shaped += float(reward)
            steps += 1
            done = terminated or truncated
        rows.append({"score": int(info.get("score", 0)), "shaped_return": shaped,
                     "steps": steps, "truncated": bool(truncated)})
    env.close()
    return rows


def bootstrap_diff_ci(a, b, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap CI of ``mean(b) - mean(a)`` resampling runs within each group."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def compare_runs(default_runs, tuned_runs) -> dict:
    """Two-sided Mann-Whitney U and bootstrap CI on per-run means (``tuned - default``)."""
    d, t = np.asarray(default_runs, float), np.asarray(tuned_runs, float)
    u, p = stats.mannwhitneyu(t, d, alternative="two-sided")
    lo, hi = bootstrap_diff_ci(d, t)
    return {"n_default": len(d), "n_tuned": len(t),
            "mean_default": float(d.mean()), "mean_tuned": float(t.mean()),
            "median_default": float(np.median(d)), "median_tuned": float(np.median(t)),
            "diff_mean": float(t.mean() - d.mean()), "diff_ci95": [lo, hi],
            "mannwhitney_u": float(u), "p_value": float(p)}
