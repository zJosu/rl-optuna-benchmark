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
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment import ENV_ID, make_env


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

    Returns
    -------
    stable_baselines3.PPO
        Trained model (mutated in place).
    """
    callbacks = []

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

    model.learn(total_timesteps=total_timesteps, callback=callbacks or None)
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
