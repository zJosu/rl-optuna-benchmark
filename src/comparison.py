"""
comparison.py
=============
Statistical comparison between a *Default* PPO agent and an
*Optuna-Optimized* PPO agent.

Methodology
-----------
1. Train a **Default** agent using the SB3 PPO defaults for
   *total_timesteps* steps.
2. Run Optuna to obtain the **best hyperparameter** configuration.
3. Train an **Optimized** agent with those hyperparameters for the same
   number of timesteps.
4. Collect *n_eval_episodes* episode rewards for each agent on a held-out
   evaluation environment.
5. Report summary statistics and run a Mann–Whitney U test to assess
   whether the improvement is statistically significant.
6. Save a comparison plot and a CSV results table to *results_dir*.

Usage example
-------------
>>> from src.comparison import run_comparison
>>> results = run_comparison(
...     env_id="CartPole-v1",
...     total_timesteps=100_000,
...     n_optuna_trials=20,
...     n_eval_episodes=30,
... )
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
    """Compute a bootstrap confidence interval for the mean.

    Parameters
    ----------
    data:
        1-D array of observations.
    n_bootstrap:
        Number of bootstrap resamples.
    ci:
        Confidence level (e.g. 0.95 for a 95% CI).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple[float, float]
        ``(lower_bound, upper_bound)`` of the confidence interval.

    Examples
    --------
    >>> lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0]), n_bootstrap=500)
    """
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
    """Run a one-sided Mann–Whitney U test.

    Tests whether *rewards_b* (Optimized) tends to be *greater* than
    *rewards_a* (Default).

    Parameters
    ----------
    rewards_a:
        Episode rewards for the reference (Default) agent.
    rewards_b:
        Episode rewards for the comparison (Optimized) agent.
    alternative:
        Passed directly to ``scipy.stats.mannwhitneyu``. Use ``"less"``
        to test H₁: A < B.

    Returns
    -------
    dict[str, float]
        ``{"statistic": float, "p_value": float}``.
    """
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
    """Generate and save a comparison figure.

    The figure contains three sub-plots:

    * **Box plot** comparing reward distributions.
    * **Violin plot** showing full reward distributions.
    * **Cumulative distribution** of episode rewards.

    Parameters
    ----------
    default_rewards:
        Episode rewards for the Default agent.
    optimized_rewards:
        Episode rewards for the Optimized agent.
    env_id:
        Environment name used in the plot title.
    results_dir:
        Directory where the figure is saved.

    Returns
    -------
    pathlib.Path
        Path to the saved PNG file.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Default vs Optuna-Optimized PPO — {env_id}",
        fontsize=14,
        fontweight="bold",
    )

    colors = {"Default": "#4C72B0", "Optimized": "#DD8452"}

    # --- Box plot ---
    axes[0].boxplot(
        [default_rewards, optimized_rewards],
        labels=["Default", "Optimized"],
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
        medianprops=dict(color="black", linewidth=2),
    )
    axes[0].set_title("Reward Distribution (Box)")
    axes[0].set_ylabel("Episode Reward")
    axes[0].set_xlabel("Agent")
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)

    # --- Violin plot ---
    parts = axes[1].violinplot(
        [default_rewards, optimized_rewards],
        positions=[1, 2],
        showmeans=True,
        showmedians=True,
    )
    for pc, color in zip(parts["bodies"], colors.values()):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Default", "Optimized"])
    axes[1].set_title("Reward Distribution (Violin)")
    axes[1].set_ylabel("Episode Reward")
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    # --- Cumulative distribution ---
    for label, rewards, color in zip(
        ["Default", "Optimized"],
        [default_rewards, optimized_rewards],
        colors.values(),
    ):
        sorted_r = np.sort(rewards)
        cdf = np.arange(1, len(sorted_r) + 1) / len(sorted_r)
        axes[2].plot(sorted_r, cdf, label=label, color=color, linewidth=2)
    axes[2].set_title("Cumulative Distribution")
    axes[2].set_xlabel("Episode Reward")
    axes[2].set_ylabel("Cumulative Probability")
    axes[2].legend()
    axes[2].grid(linestyle="--", alpha=0.7)

    plt.tight_layout()
    save_path = results_dir / f"comparison_{env_id.replace('-', '_')}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Comparison] Plot saved to '{save_path}'")
    return save_path


# ---------------------------------------------------------------------------
# Main comparison runner
# ---------------------------------------------------------------------------


def run_comparison(
    env_id: str = "CartPole-v1",
    total_timesteps: int = 100_000,
    n_optuna_trials: int = 20,
    optuna_train_timesteps: int = 50_000,
    n_eval_episodes: int = 30,
    train_seed: int = 42,
    eval_seed: int = 123,
    results_dir: Optional[str | Path] = None,
) -> dict:
    """Run the full Default-vs-Optimized comparison pipeline.

    Steps
    -----
    1. Train a Default PPO agent.
    2. Run Optuna hyperparameter search.
    3. Train an Optimized PPO agent with the best hyperparameters.
    4. Collect episode rewards for both agents.
    5. Run statistical tests and build a results summary.
    6. Save artefacts (models, CSV, plot) to *results_dir*.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.
    total_timesteps:
        Training budget for both the Default and Optimized agents.
    n_optuna_trials:
        Number of Optuna trials for hyperparameter search.
    optuna_train_timesteps:
        Timesteps used *per trial* during Optuna optimization (can be
        smaller than *total_timesteps* to speed up the search).
    n_eval_episodes:
        Number of evaluation episodes used for statistical comparison.
    train_seed:
        Random seed for training reproducibility.
    eval_seed:
        Random seed for evaluation (kept separate from training seed).
    results_dir:
        Directory where all outputs are saved. Defaults to ``results/``.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``"default_rewards"``    : np.ndarray of Default agent rewards.
        - ``"optimized_rewards"``  : np.ndarray of Optimized agent rewards.
        - ``"summary"``            : pandas.DataFrame with summary statistics.
        - ``"mw_test"``            : dict with Mann–Whitney U test results.
        - ``"best_hyperparams"``   : dict of best Optuna hyperparameters.
        - ``"plot_path"``          : Path to the comparison plot.

    Examples
    --------
    >>> results = run_comparison("CartPole-v1", total_timesteps=100_000)
    >>> print(results["summary"])
    """
    results_dir = Path(results_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Step 1 – Default agent                                               #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(f"[Comparison] Training Default PPO on '{env_id}' ...")
    print("=" * 60)

    default_model = build_agent(env_id, hyperparams={}, seed=train_seed)
    default_model = train_agent(default_model, total_timesteps=total_timesteps)
    save_agent(default_model, results_dir / "default_agent")
    print("[Comparison] Default agent trained and saved.")

    # ------------------------------------------------------------------ #
    # Step 2 – Hyperparameter optimisation                                 #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(f"[Comparison] Running Optuna optimisation ({n_optuna_trials} trials)...")
    print("=" * 60)

    best_hyperparams, study = run_optimization(
        env_id=env_id,
        n_trials=n_optuna_trials,
        train_timesteps=optuna_train_timesteps,
        seed=train_seed,
        results_dir=results_dir,
    )

    # ------------------------------------------------------------------ #
    # Step 3 – Optimized agent                                             #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(f"[Comparison] Training Optimized PPO on '{env_id}' ...")
    print("=" * 60)

    optimized_model = build_agent(
        env_id, hyperparams=best_hyperparams, seed=train_seed
    )
    optimized_model = train_agent(optimized_model, total_timesteps=total_timesteps)
    save_agent(optimized_model, results_dir / "optimized_agent")
    print("[Comparison] Optimized agent trained and saved.")

    # ------------------------------------------------------------------ #
    # Step 4 – Collect episode rewards                                     #
    # ------------------------------------------------------------------ #
    print(f"\n[Comparison] Evaluating both agents ({n_eval_episodes} episodes each)...")

    default_rewards = collect_episode_rewards(
        default_model, env_id, n_episodes=n_eval_episodes, seed=eval_seed
    )
    optimized_rewards = collect_episode_rewards(
        optimized_model, env_id, n_episodes=n_eval_episodes, seed=eval_seed
    )

    # ------------------------------------------------------------------ #
    # Step 5 – Statistical analysis                                        #
    # ------------------------------------------------------------------ #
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

    summary = pd.DataFrame(
        [
            _stats(default_rewards, "Default"),
            _stats(optimized_rewards, "Optimized"),
        ]
    ).set_index("Agent")

    # ------------------------------------------------------------------ #
    # Step 6 – Persist results                                             #
    # ------------------------------------------------------------------ #
    summary_csv = results_dir / f"comparison_summary_{env_id.replace('-', '_')}.csv"
    summary.to_csv(summary_csv)
    print(f"[Comparison] Summary saved to '{summary_csv}'")

    params_json = results_dir / "best_hyperparams.json"
    with open(params_json, "w", encoding="utf-8") as fh:
        json.dump(best_hyperparams, fh, indent=2)
    print(f"[Comparison] Best hyperparams saved to '{params_json}'")

    plot_path = plot_comparison(default_rewards, optimized_rewards, env_id, results_dir)

    # ------------------------------------------------------------------ #
    # Console summary                                                      #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(summary.to_string())
    print(
        f"\nMann–Whitney U test (H₁: Default < Optimized): "
        f"U={mw_test['statistic']:.1f}, p={mw_test['p_value']:.4f}"
    )
    significant = mw_test["p_value"] < 0.05
    print(
        f"Result: {'Statistically significant improvement (p < 0.05)' if significant else 'No statistically significant improvement (p ≥ 0.05)'}"
    )

    return {
        "default_rewards": default_rewards,
        "optimized_rewards": optimized_rewards,
        "summary": summary,
        "mw_test": mw_test,
        "best_hyperparams": best_hyperparams,
        "plot_path": plot_path,
    }
