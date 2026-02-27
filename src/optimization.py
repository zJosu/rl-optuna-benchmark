"""
optimization.py
===============
Optuna-based hyperparameter optimisation for a PPO agent playing
**Flappy Bird** (``FlappyBird-v0``).

Each trial trains a PPO agent for a fixed timestep budget and returns
the mean evaluation reward as the objective.  We use the TPE sampler
with Median Pruning to discard unpromising trials early.

Tuned hyperparameters
---------------------
+-------------------+-------------------------------+
| Hyperparameter    | Search range                  |
+===================+===============================+
| learning_rate     | [1e-5, 1e-2] (log-uniform)    |
+-------------------+-------------------------------+
| gamma             | [0.90, 0.9999]                |
+-------------------+-------------------------------+
| n_steps           | {512, 1024, 2048, 4096}       |
+-------------------+-------------------------------+
| ent_coef          | [1e-8, 0.05] (log-uniform)    |
+-------------------+-------------------------------+
| gae_lambda        | [0.90, 0.999]                 |
+-------------------+-------------------------------+
| clip_range        | [0.1, 0.4]                    |
+-------------------+-------------------------------+
| batch_size        | {64, 128, 256, 512}           |
+-------------------+-------------------------------+
| n_epochs          | [3, 15]                       |
+-------------------+-------------------------------+

Usage example
-------------
>>> from src.optimization import run_optimization
>>> best_params, study = run_optimization(n_trials=20, train_timesteps=100_000)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
import mlflow

from src.environment import ENV_ID, make_env

# Suppress verbose warnings during optimisation
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Optuna Pruning Callback
# ---------------------------------------------------------------------------

class TrialEvalCallback(EvalCallback):
    """Callback used for evaluating and reporting a trial."""

    def __init__(
        self,
        eval_env,
        trial: optuna.Trial,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        deterministic: bool = True,
        verbose: int = 0,
    ):
        super().__init__(
            eval_env=eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=eval_freq,
            deterministic=deterministic,
            verbose=verbose,
        )
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            super()._on_step()
            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            # Prune trial if need
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return True


# ---------------------------------------------------------------------------
# Search-space definition
# ---------------------------------------------------------------------------


def _sample_ppo_params(trial: optuna.Trial) -> dict:
    """Sample PPO hyperparameters for one Optuna trial.

    The search space is tailored for Flappy Bird: we include ``n_steps``
    values up to 4096 (the bird can survive many frames) and keep
    ``ent_coef`` low since excessive exploration hurts the sparse-reward
    structure.
    """
    n_steps = trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096])
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    batch_size = min(batch_size, n_steps)  # SB3 requirement

    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": trial.suggest_int("n_epochs", 3, 15),
        "gamma": trial.suggest_float("gamma", 0.90, 0.9999),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.90, 0.999),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.05, log=True),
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
    """Return a closed-over Optuna objective callable."""

    def objective(trial: optuna.Trial) -> float:
        hyperparams = _sample_ppo_params(trial)
        trial_seed = seed + trial.number

        # Start a nested MLflow run for each trial
        with mlflow.start_run(run_name=f"Trial_{trial.number}", nested=True):
            mlflow.log_params(hyperparams)
            mlflow.log_param("trial_seed", trial_seed)

            train_env = DummyVecEnv(
                [lambda: make_env(env_id, seed=trial_seed, record_stats=False)]
            )
            eval_env = DummyVecEnv(
                [lambda: make_env(env_id, seed=0, record_stats=False)]
            )
            
            # Create the callback that will periodically evaluate and report to Optuna
            eval_callback = TrialEvalCallback(
                eval_env, trial, n_eval_episodes=n_eval_episodes, eval_freq=int(train_timesteps / 5)
            )

            model = PPO(
                policy="MlpPolicy",
                env=train_env,
                seed=trial_seed,
                verbose=0,
                **hyperparams,
            )
            
            try:
                model.learn(total_timesteps=train_timesteps, callback=eval_callback)
            except AssertionError as e:
                # Sometimes, random hyperparams can lead to NaN gradients
                print(f"Trial {trial.number} failed with error: {e}")
                raise optuna.exceptions.TrialPruned()
                
            train_env.close()
            
            if eval_callback.is_pruned:
                eval_env.close()
                raise optuna.exceptions.TrialPruned()

            mean_reward, std_reward = evaluate_policy(
                model, eval_env,
                n_eval_episodes=n_eval_episodes,
                deterministic=True,
            )
            eval_env.close()

            mlflow.log_metric("mean_reward", float(mean_reward))
            mlflow.log_metric("std_reward", float(std_reward))

            return float(mean_reward)

    return objective


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------


def run_optimization(
    env_id: str = ENV_ID,
    n_trials: int = 30,
    train_timesteps: int = 100_000,
    n_eval_episodes: int = 10,
    seed: int = 42,
    n_startup_trials: int = 5,
    n_warmup_steps: int = 5,
    results_dir: Optional[str | Path] = None,
    study_name: Optional[str] = None,
) -> tuple[dict, optuna.Study]:
    """Run Optuna hyperparameter search for PPO on Flappy Bird.

    Parameters
    ----------
    env_id:
        Gymnasium env id (default ``FlappyBird-v0``).
    n_trials:
        Number of Optuna trials.
    train_timesteps:
        Training steps **per trial**.
    n_eval_episodes:
        Episodes to evaluate each trial's agent.
    seed:
        Master random seed.
    n_startup_trials:
        Random trials before TPE kicks in.
    n_warmup_steps:
        Steps before pruning is considered.
    results_dir:
        Output directory for artefacts.
    study_name:
        Optuna study name.

    Returns
    -------
    tuple[dict, optuna.Study]
        ``(best_params, study)``.
    """
    results_dir = Path(results_dir or "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    study_name = study_name or f"ppo_{env_id.replace('-', '_')}_optimisation"

    sampler = TPESampler(n_startup_trials=n_startup_trials, seed=seed)
    pruner = MedianPruner(
        n_startup_trials=n_startup_trials, n_warmup_steps=n_warmup_steps
    )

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

    print(f"\n[Optimisation] Starting {n_trials} trials for '{env_id}' ...")
    
    mlflow.set_experiment(study_name)
    with mlflow.start_run(run_name="Optuna_Optimization"):
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("train_timesteps", train_timesteps)
        
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        # Log best parameters to the parent run
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_mean_reward", study.best_value)

    best_params = study.best_params.copy()
    if "batch_size" in best_params and "n_steps" in best_params:
        best_params["batch_size"] = min(
            best_params["batch_size"], best_params["n_steps"]
        )

    _save_study_results(study, results_dir, study_name)

    print(f"\n[Optimisation] Best trial: #{study.best_trial.number}")
    print(f"[Optimisation] Best mean reward: {study.best_value:.2f}")
    print(f"[Optimisation] Best hyperparameters: {best_params}")

    return best_params, study


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _save_study_results(
    study: optuna.Study,
    results_dir: Path,
    study_name: str,
) -> None:
    """Save trial data to CSV and a human-readable summary."""
    import pandas as pd

    trials_df = study.trials_dataframe()
    csv_path = results_dir / f"{study_name}_trials.csv"
    trials_df.to_csv(csv_path, index=False)
    print(f"[Optimisation] Trials saved to '{csv_path}'")

    summary_path = results_dir / f"{study_name}_best_params.txt"
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(f"Study: {study_name}\n")
        fh.write(f"Number of trials: {len(study.trials)}\n")
        fh.write(f"Best trial number: {study.best_trial.number}\n")
        fh.write(f"Best mean reward: {study.best_value:.4f}\n\n")
        fh.write("Best hyperparameters:\n")
        for key, value in study.best_params.items():
            fh.write(f"  {key}: {value}\n")
    print(f"[Optimisation] Summary saved to '{summary_path}'")


def get_optimization_importance(study: optuna.Study) -> dict[str, float]:
    """Compute fANOVA hyperparameter importance scores.

    Returns
    -------
    dict[str, float]
        Mapping name → importance (sums to 1).
    """
    return dict(optuna.importance.get_param_importances(study))
