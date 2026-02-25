"""
comparison.py
=============
Statistical comparison between a *Default* PPO agent and an
*Optuna-Optimized* PPO agent on **Flappy Bird** (``FlappyBird-v0``).

Pipeline
--------
1. Train a **Default** agent (SB3 PPO defaults) for *total_timesteps*.
2. Run Optuna to find the **best hyperparameters**.
3. Train an **Optimized** agent with those hyperparameters.
4. Collect episode rewards for both agents.
5. Compute summary statistics + Mann-Whitney U test.
6. Save comparison plots and CSV results table.

Usage example
-------------
>>> from src.comparison import run_comparison
>>> results = run_comparison(total_timesteps=200_000, n_optuna_trials=20)
>>> print(results["summary"])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.agent import (
    build_agent,
    collect_episode_rewards,
    save_agent,
    train_agent,
)
from src.environment import ENV_ID
from src.optimization import run_optimization


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def bootstrap_ci(
    data: np.ndarray,
    n_bootstrap: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute a bootstrap confidence interval for the mean."""
    rng = np.random.default_rng(seed)
    boot_means = [
        rng.choice(data, size=len(data), replace=True).mean()
        for _ in range(n_bootstrap)
    ]
    alpha = (1.0 - ci) / 2.0
    lower = float(np.quantile(boot_means, alpha))
    upper = float(np.quantile(boot_means, 1.0 - alpha))
    return lower, upper


def mann_whitney_test(
    rewards_a: np.ndarray,
    rewards_b: np.ndarray,
    alternative: str = "less",
) -> dict[str, float]:
    """One-sided Mann-Whitney U test (H1: A < B)."""
    stat, p_value = stats.mannwhitneyu(rewards_a, rewards_b, alternative=alternative)
    return {"statistic": float(stat), "p_value": float(p_value)}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_comparison(
    default_rewards: np.ndarray,
    optimized_rewards: np.ndarray,
    env_id: str,
    results_dir: Path,
) -> Path:
    """Generate box-plot, violin-plot and CDF comparison figure."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Agent Comparison — {env_id}", fontsize=14, fontweight="bold")

    labels = ["Default", "Optimized"]
    colors = ["#4878CF", "#6ACC65"]

    # Box plot
    bp = axes[0].boxplot(
        [default_rewards, optimized_rewards],
        labels=labels, patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_ylabel("Episode Reward (score)")
    axes[0].set_title("Box Plot")
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)

    # Violin plot
    vp = axes[1].violinplot(
        [default_rewards, optimized_rewards],
        positions=[1, 2], showmedians=True, showextrema=True,
    )
    for body, color in zip(vp["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.7)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Episode Reward (score)")
    axes[1].set_title("Violin Plot")
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)

    # Empirical CDF
    for rewards, label, color in zip(
        [default_rewards, optimized_rewards], labels, colors
    ):
        sorted_r = np.sort(rewards)
        cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
        axes[2].plot(sorted_r, cdf, label=label, color=color, linewidth=2)
    axes[2].set_xlabel("Episode Reward (score)")
    axes[2].set_ylabel("Cumulative Probability")
    axes[2].set_title("Empirical CDF")
    axes[2].legend()
    axes[2].grid(linestyle="--", alpha=0.6)

    plt.tight_layout()
    plot_path = results_dir / f"comparison_{env_id.replace('-', '_')}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Comparison] Plot saved to '{plot_path}'")
    return plot_path


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------


def run_comparison(
    env_id: str = ENV_ID,
    total_timesteps: int = 200_000,
    n_optuna_trials: int = 20,
    optuna_train_timesteps: Optional[int] = None,
    n_eval_episodes: int = 30,
    train_seed: int = 42,
    eval_seed: int = 123,
    results_dir: Optional[str | Path] = None,
) -> dict:
    """Full Default-vs-Optimized PPO comparison pipeline for Flappy Bird.

    Returns dict with ``default_rewards``, ``optimized_rewards``,
    ``summary`` (DataFrame), ``mw_test``, ``best_hyperparams``, ``plot_path``.
    """
    results_dir = Path(results_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    if optuna_train_timesteps is None:
        optuna_train_timesteps = total_timesteps // 2

    # --- Step 1: Default agent ---
    print("\n" + "=" * 60)
    print(f"[Comparison] Training Default PPO on '{env_id}' ...")
    print("=" * 60)

    default_model = build_agent(env_id, hyperparams={}, seed=train_seed)
    default_model = train_agent(default_model, total_timesteps=total_timesteps)
    save_agent(default_model, results_dir / "default_agent")
    print("[Comparison] Default agent trained and saved.")

    # --- Step 2: Hyperparameter optimisation ---
    print("\n" + "=" * 60)
    print(f"[Comparison] Running Optuna optimisation ({n_optuna_trials} trials) ...")
    print("=" * 60)

    best_hyperparams, study = run_optimization(
        env_id=env_id,
        n_trials=n_optuna_trials,
        train_timesteps=optuna_train_timesteps,
        seed=train_seed,
        results_dir=results_dir,
    )

    # --- Step 3: Optimized agent ---
    print("\n" + "=" * 60)
    print(f"[Comparison] Training Optimized PPO on '{env_id}' ...")
    print("=" * 60)

    optimized_model = build_agent(env_id, hyperparams=best_hyperparams, seed=train_seed)
    optimized_model = train_agent(optimized_model, total_timesteps=total_timesteps)
    save_agent(optimized_model, results_dir / "optimized_agent")
    print("[Comparison] Optimized agent trained and saved.")

    # --- Step 4: Evaluate ---
    print(f"\n[Comparison] Evaluating both agents ({n_eval_episodes} episodes) ...")

    default_rewards = collect_episode_rewards(
        default_model, env_id, n_episodes=n_eval_episodes, seed=eval_seed,
    )
    optimized_rewards = collect_episode_rewards(
        optimized_model, env_id, n_episodes=n_eval_episodes, seed=eval_seed,
    )

    # --- Step 5: Statistical analysis ---
    mw_test = mann_whitney_test(default_rewards, optimized_rewards, alternative="less")

    def _stats(rewards: np.ndarray, label: str) -> dict:
        lo, hi = bootstrap_ci(rewards)
        return {
            "Agent": label,
            "Mean": float(np.mean(rewards)),
            "Std": float(np.std(rewards)),
            "Median": float(np.median(rewards)),
            "Min": float(np.min(rewards)),
            "Max": float(np.max(rewards)),
            "CI_95_low": lo,
            "CI_95_high": hi,
        }

    summary = pd.DataFrame([
        _stats(default_rewards, "Default"),
        _stats(optimized_rewards, "Optimized"),
    ]).set_index("Agent")

    # --- Step 6: Persist results ---
    summary_csv = results_dir / f"comparison_summary_{env_id.replace('-', '_')}.csv"
    summary.to_csv(summary_csv)
    print(f"[Comparison] Summary saved to '{summary_csv}'")

    params_json = results_dir / "best_hyperparams.json"
    with open(params_json, "w", encoding="utf-8") as fh:
        json.dump(best_hyperparams, fh, indent=2)
    print(f"[Comparison] Best hyperparams saved to '{params_json}'")

    plot_path = plot_comparison(default_rewards, optimized_rewards, env_id, results_dir)

    # --- Console summary ---
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(summary.to_string())
    print(
        f"\nMann-Whitney U test (H1: Default < Optimized): "
        f"U={mw_test['statistic']:.1f}, p={mw_test['p_value']:.4f}"
    )
    significant = mw_test["p_value"] < 0.05
    verdict = (
        "Statistically significant improvement (p < 0.05)"
        if significant
        else "No statistically significant improvement (p >= 0.05)"
    )
    print(f"Result: {verdict}")

    return {
        "default_rewards": default_rewards,
        "optimized_rewards": optimized_rewards,
        "summary": summary,
        "mw_test": mw_test,
        "best_hyperparams": best_hyperparams,
        "plot_path": plot_path,
    }
