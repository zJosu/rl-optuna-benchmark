"""
optimization.py
===============
Optuna-based hyperparameter optimisation for PPO agents.

The module exposes a single high-level entry point (:func:`run_optimization`)
that trains an Optuna study, returns the best hyperparameter configuration,
and persists the study results to disk.

Methodology
-----------
Each Optuna *trial* trains a PPO agent for a fixed budget of timesteps and
returns the mean evaluation reward as the objective. We use the Tree-structured
Parzen Estimator (TPE) sampler (Optuna default) together with Median Pruning to
discard unpromising trials early, reducing wall-clock time.

Hyperparameter search space
---------------------------
+-------------------+-------------------------------+
| Hyperparameter    | Search range                  |
+===================+===============================+
| learning_rate     | [1e-5, 1e-2] (log-uniform)    |
+-------------------+-------------------------------+
| n_steps           | {256, 512, 1024, 2048}        |
+-------------------+-------------------------------+
| batch_size        | {32, 64, 128, 256}            |
+-------------------+-------------------------------+
| n_epochs          | [3, 20]                       |
+-------------------+-------------------------------+
| gamma             | [0.90, 0.9999]                |
+-------------------+-------------------------------+
| gae_lambda        | [0.90, 0.999]                 |
+-------------------+-------------------------------+
| clip_range        | [0.1, 0.4]                    |
+-------------------+-------------------------------+
| ent_coef          | [1e-8, 0.1] (log-uniform)     |
+-------------------+-------------------------------+

Usage example
-------------
>>> from src.optimization import run_optimization
>>> best_params, study = run_optimization(
...     env_id="CartPole-v1",
...     n_trials=20,
...     train_timesteps=50_000,
... )
>>> print(best_params)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment import make_env


# Suppress verbose SB3 / gym warnings during optimisation
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Search-space definition
# ---------------------------------------------------------------------------


def _sample_ppo_params(trial: optuna.Trial) -> dict:
    """Sample PPO hyperparameters for a single Optuna trial.

    Parameters
    ----------
    trial:
        Active Optuna trial object used to suggest hyperparameter values.

    Returns
    -------
    dict
        Hyperparameter dictionary compatible with :func:`src.agent.build_agent`.
    """
    n_steps = trial.suggest_categorical("n_steps", [256, 512, 1024, 2048])
    # batch_size must divide n_steps * n_envs (here n_envs=1)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    # Clip batch_size to be at most n_steps to avoid SB3 assertion error
    batch_size = min(batch_size, n_steps)

    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": trial.suggest_int("n_epochs", 3, 20),
        "gamma": trial.suggest_float("gamma", 0.90, 0.9999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.90, 0.999),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.1, log=True),
    }


# ---------------------------------------------------------------------------
# Objective function
# ---------------------------------------------------------------------------


def _make_objective(
    env_id: str,
    train_timesteps: int,
    n_eval_episodes: int,
    seed: int,
):
    """Factory that creates a closed-over Optuna objective function.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.
    train_timesteps:
        Number of training steps per trial.
    n_eval_episodes:
        Number of evaluation episodes used to compute the trial objective value.
    seed:
        Base random seed; each trial uses ``seed + trial.number`` for
        training and a fixed separate seed for evaluation.

    Returns
    -------
    Callable[[optuna.Trial], float]
        Optuna-compatible objective callable.
    """

    def objective(trial: optuna.Trial) -> float:
        """Train a PPO agent and return mean evaluation reward.

        Parameters
        ----------
        trial:
            Active Optuna trial.

        Returns
        -------
        float
            Mean reward over *n_eval_episodes* deterministic episodes.
        """
        hyperparams = _sample_ppo_params(trial)
        trial_seed = seed + trial.number

        # Build and train the agent on a fresh environment
        train_env = DummyVecEnv(
            [lambda: make_env(env_id, seed=trial_seed, record_stats=False)]
        )
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            seed=trial_seed,
            verbose=0,
            **hyperparams,
        )
        model.learn(total_timesteps=train_timesteps)
        train_env.close()

        # Evaluate on a held-out environment (fixed seed for comparability)
        eval_env = DummyVecEnv(
            [lambda: make_env(env_id, seed=0, record_stats=False)]
        )
        mean_reward, _ = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
        )
        eval_env.close()

        return float(mean_reward)

    return objective


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------


def run_optimization(
    env_id: str = "CartPole-v1",
    n_trials: int = 30,
    train_timesteps: int = 50_000,
    n_eval_episodes: int = 10,
    seed: int = 42,
    n_startup_trials: int = 5,
    n_warmup_steps: int = 5,
    results_dir: Optional[str | Path] = None,
    study_name: Optional[str] = None,
) -> tuple[dict, optuna.Study]:
    """Run Optuna hyperparameter optimisation for a PPO agent.

    The function creates an in-memory Optuna study (TPE sampler + Median
    pruner), executes *n_trials* trials, and returns the best hyperparameter
    configuration along with the study object for further analysis.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier (e.g. ``"CartPole-v1"``).
    n_trials:
        Total number of Optuna trials to run.
    train_timesteps:
        Number of environment steps for each trial's training phase.
    n_eval_episodes:
        Number of episodes used to evaluate each trial's agent.
    seed:
        Master random seed for reproducibility.
    n_startup_trials:
        Number of random (non-TPE) trials before the sampler kicks in.
    n_warmup_steps:
        Number of steps each trial must complete before pruning is considered.
    results_dir:
        Directory where optimisation artefacts are saved. Defaults to
        ``results/``.
    study_name:
        Optional name for the Optuna study. Defaults to
        ``f"ppo_{env_id}_optimisation"``.

    Returns
    -------
    tuple[dict, optuna.Study]
        ``(best_params, study)`` where *best_params* is ready to be passed to
        :func:`src.agent.build_agent`.

    Examples
    --------
    >>> best_params, study = run_optimization("CartPole-v1", n_trials=20)
    >>> print("Best trial value:", study.best_value)
    """
    results_dir = Path(results_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    study_name = study_name or f"ppo_{env_id.replace('-', '_')}_optimisation"

    sampler = TPESampler(n_startup_trials=n_startup_trials, seed=seed)
    pruner = MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=n_warmup_steps)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    objective = _make_objective(
        env_id=env_id,
        train_timesteps=train_timesteps,
        n_eval_episodes=n_eval_episodes,
        seed=seed,
    )

    print(f"\n[Optimization] Starting {n_trials} trials for '{env_id}' ...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params.copy()

    # Ensure batch_size <= n_steps (constraint enforced in sampler but persist)
    if "batch_size" in best_params and "n_steps" in best_params:
        best_params["batch_size"] = min(
            best_params["batch_size"], best_params["n_steps"]
        )

    _save_study_results(study, results_dir, study_name)

    print(f"\n[Optimization] Best trial: #{study.best_trial.number}")
    print(f"[Optimization] Best mean reward: {study.best_value:.2f}")
    print(f"[Optimization] Best hyperparameters: {best_params}")

    return best_params, study


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _save_study_results(
    study: optuna.Study,
    results_dir: Path,
    study_name: str,
) -> None:
    """Persist Optuna study results to CSV and a human-readable summary.

    Parameters
    ----------
    study:
        Completed Optuna study.
    results_dir:
        Target directory.
    study_name:
        Used as the filename stem.
    """
    import pandas as pd  # local import to keep module lightweight

    trials_df = study.trials_dataframe()
    csv_path = results_dir / f"{study_name}_trials.csv"
    trials_df.to_csv(csv_path, index=False)
    print(f"[Optimization] Trials saved to '{csv_path}'")

    summary_path = results_dir / f"{study_name}_best_params.txt"
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(f"Study: {study_name}\n")
        fh.write(f"Number of trials: {len(study.trials)}\n")
        fh.write(f"Best trial number: {study.best_trial.number}\n")
        fh.write(f"Best mean reward: {study.best_value:.4f}\n\n")
        fh.write("Best hyperparameters:\n")
        for key, value in study.best_params.items():
            fh.write(f"  {key}: {value}\n")
    print(f"[Optimization] Summary saved to '{summary_path}'")


def get_optimization_importance(study: optuna.Study) -> dict[str, float]:
    """Compute hyperparameter importance scores from a completed study.

    Uses Optuna's *fANOVA* importance estimator (requires ``scikit-learn``).

    Parameters
    ----------
    study:
        Completed Optuna study with at least 4 completed trials.

    Returns
    -------
    dict[str, float]
        Mapping from hyperparameter name to importance score (values sum to 1).

    Examples
    --------
    >>> importance = get_optimization_importance(study)
    >>> for name, score in sorted(importance.items(), key=lambda x: -x[1]):
    ...     print(f"  {name}: {score:.3f}")
    """
    importance = optuna.importance.get_param_importances(study)
    return dict(importance)
