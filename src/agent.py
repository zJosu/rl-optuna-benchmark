"""
agent.py
========
Training and evaluation helpers for a Stable-Baselines3 **PPO** agent
playing Flappy Bird (``FlappyBird-v0``).

Responsibilities
----------------
- Build agents with explicit hyperparameter dictionaries.
- Train with optional evaluation callbacks.
- Deterministic evaluation over N episodes.
- Persist / load trained models.

Usage example
-------------
>>> from src.agent import build_agent, train_agent, evaluate_agent
>>> model = build_agent(hyperparams={"learning_rate": 3e-4})
>>> model = train_agent(model, total_timesteps=200_000)
>>> mean_reward, std_reward = evaluate_agent(model, n_eval_episodes=20)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
import mlflow

from src.environment import ENV_ID, make_env


# ---------------------------------------------------------------------------
# MLflow Callback
# ---------------------------------------------------------------------------

class MLflowCallback(BaseCallback):
    """Custom callback for logging to MLflow."""
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # Log metrics from the SB3 logger
        for key, value in self.logger.name_to_value.items():
            mlflow.log_metric(key, value, step=self.num_timesteps)
        return True


# ---------------------------------------------------------------------------
# Default hyperparameter baseline (SB3 PPO defaults)
# ---------------------------------------------------------------------------

DEFAULT_HYPERPARAMS: dict = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy": "MlpPolicy",
}


# ---------------------------------------------------------------------------
# Agent construction
# ---------------------------------------------------------------------------


def build_agent(
    env_id: str = ENV_ID,
    hyperparams: Optional[dict] = None,
    seed: int = 42,
    verbose: int = 0,
) -> PPO:
    """Construct a PPO agent for Flappy Bird.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier (default ``FlappyBird-v0``).
    hyperparams:
        PPO hyperparameters — missing keys fall back to
        :data:`DEFAULT_HYPERPARAMS`.  Pass ``{}`` for all defaults.
    seed:
        Random seed.
    verbose:
        SB3 verbosity (0 = silent, 1 = info, 2 = debug).

    Returns
    -------
    stable_baselines3.PPO
        Initialised (untrained) PPO model.
    """
    params = {**DEFAULT_HYPERPARAMS, **(hyperparams or {})}
    policy = params.pop("policy", "MlpPolicy")

    env = DummyVecEnv([lambda: make_env(env_id, seed=seed, record_stats=False)])

    model = PPO(
        policy=policy,
        env=env,
        seed=seed,
        verbose=verbose,
        **params,
    )
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_agent(
    model: PPO,
    total_timesteps: int = 200_000,
    eval_env_id: Optional[str] = None,
    eval_freq: int = 10_000,
    results_dir: Optional[str | Path] = None,
    experiment_name: str = "PPO_Training",
    run_name: Optional[str] = None,
) -> PPO:
    """Train a PPO agent.

    Parameters
    ----------
    model:
        Initialised ``PPO`` instance.
    total_timesteps:
        Maximum environment steps.
    eval_env_id:
        If given, create an eval environment and attach an ``EvalCallback``.
    eval_freq:
        Steps between evaluations.
    results_dir:
        Directory for the best-model checkpoint.
    experiment_name:
        Name of the MLflow experiment.
    run_name:
        Name of the MLflow run.

    Returns
    -------
    stable_baselines3.PPO
        Trained model (mutated in place).
    """
    callbacks = [MLflowCallback()]

    if eval_env_id is not None:
        save_path = Path(results_dir or "results") / "best_model"
        save_path.mkdir(parents=True, exist_ok=True)
        eval_env = DummyVecEnv(
            [lambda: make_env(eval_env_id, seed=0, record_stats=False)]
        )
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(save_path),
                eval_freq=eval_freq,
                verbose=0,
            )
        )

    # Setup MLflow tracking
    mlflow.set_experiment(experiment_name)
    
    # Check if there's an active run, if not start one
    active_run = mlflow.active_run()
    if active_run is None:
        run = mlflow.start_run(run_name=run_name)
    else:
        run = active_run

    try:
        # Log basic parameters
        mlflow.log_param("total_timesteps", total_timesteps)
        mlflow.log_param("policy", type(model.policy).__name__)
        mlflow.log_param("learning_rate", model.learning_rate)
        mlflow.log_param("n_steps", model.n_steps)
        mlflow.log_param("batch_size", model.batch_size)
        mlflow.log_param("n_epochs", model.n_epochs)
        mlflow.log_param("gamma", model.gamma)
        mlflow.log_param("gae_lambda", model.gae_lambda)
        mlflow.log_param("clip_range", model.clip_range)
        mlflow.log_param("ent_coef", model.ent_coef)
        
        model.learn(total_timesteps=total_timesteps, callback=callbacks)
    finally:
        if active_run is None:
            mlflow.end_run()

    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_agent(
    model: BaseAlgorithm,
    env_id: str = ENV_ID,
    n_eval_episodes: int = 20,
    seed: int = 123,
    deterministic: bool = True,
) -> tuple[float, float]:
    """Evaluate a trained agent.

    Returns
    -------
    tuple[float, float]
        ``(mean_reward, std_reward)`` over *n_eval_episodes*.
    """
    eval_env = DummyVecEnv(
        [lambda: make_env(env_id, seed=seed, record_stats=False)]
    )
    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=n_eval_episodes,
        deterministic=deterministic,
    )
    eval_env.close()
    return float(mean_reward), float(std_reward)


def collect_episode_rewards(
    model: BaseAlgorithm,
    env_id: str = ENV_ID,
    n_episodes: int = 30,
    seed: int = 123,
    deterministic: bool = True,
) -> np.ndarray:
    """Collect per-episode rewards for statistical analysis.

    Returns
    -------
    numpy.ndarray
        1-D array of shape ``(n_episodes,)``.
    """
    env = make_env(env_id, seed=seed, record_stats=False)
    episode_rewards: list[float] = []

    for ep_idx in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep_idx)
        done = False
        total_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
        episode_rewards.append(total_reward)

    env.close()
    return np.array(episode_rewards, dtype=np.float64)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_agent(model: BaseAlgorithm, path: str | Path) -> Path:
    """Save a trained model to disk.

    Returns
    -------
    pathlib.Path
        Resolved path with ``.zip`` suffix.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path.with_suffix(".zip")


def load_agent(path: str | Path, env_id: str = ENV_ID) -> PPO:
    """Load a previously saved PPO model.

    Returns
    -------
    stable_baselines3.PPO
    """
    env = DummyVecEnv([lambda: make_env(env_id, seed=42, record_stats=False)])
    model = PPO.load(str(path), env=env)
    return model
