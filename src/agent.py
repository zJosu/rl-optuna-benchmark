"""
agent.py
========
Training and evaluation helpers for Stable-Baselines3 PPO agents.

This module provides a thin, experiment-friendly wrapper around SB3's PPO
implementation. It handles:

- Building agents with explicit hyperparameter dictionaries.
- Training with optional progress callbacks.
- Deterministic evaluation across multiple episodes.
- Persisting / loading trained models.

Usage example
-------------
>>> from src.agent import build_agent, train_agent, evaluate_agent
>>> from src.environment import make_env
>>> env = make_env("CartPole-v1")
>>> model = build_agent(env, hyperparams={"learning_rate": 3e-4})
>>> model = train_agent(model, total_timesteps=50_000)
>>> mean_reward, std_reward = evaluate_agent(model, env, n_eval_episodes=10)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment import make_env


# ---------------------------------------------------------------------------
# Default hyperparameter baseline (mirrors SB3 PPO defaults)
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
    env_id: str = "CartPole-v1",
    hyperparams: Optional[dict] = None,
    seed: int = 42,
    verbose: int = 0,
) -> PPO:
    """Construct a PPO agent with the given hyperparameters.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier used to create the training environment.
    hyperparams:
        Dictionary of PPO hyperparameters. Missing keys fall back to
        :data:`DEFAULT_HYPERPARAMS`. Pass an empty dict ``{}`` to use
        *all* defaults.
    seed:
        Random seed for reproducibility.
    verbose:
        SB3 verbosity level (0 = silent, 1 = training info, 2 = debug).

    Returns
    -------
    stable_baselines3.PPO
        Initialised (but *not yet trained*) PPO model.

    Examples
    --------
    >>> model = build_agent("CartPole-v1", hyperparams={"learning_rate": 1e-3})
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
    total_timesteps: int = 100_000,
    eval_env_id: Optional[str] = None,
    eval_freq: int = 10_000,
    reward_threshold: Optional[float] = None,
    results_dir: Optional[str | Path] = None,
) -> PPO:
    """Train a PPO agent, optionally with early stopping.

    Parameters
    ----------
    model:
        An initialised (untrained) ``PPO`` instance.
    total_timesteps:
        Maximum number of environment steps to train for.
    eval_env_id:
        If provided, create a separate evaluation environment and attach an
        :class:`~stable_baselines3.common.callbacks.EvalCallback`.
    eval_freq:
        How often (in steps) to run the evaluation callback.
    reward_threshold:
        If set together with *eval_env_id*, training stops early when the
        mean evaluation reward exceeds this value.
    results_dir:
        Directory where the best model checkpoint is saved by ``EvalCallback``.
        Defaults to ``results/best_model``.

    Returns
    -------
    stable_baselines3.PPO
        The trained model (same object, mutated in place).

    Examples
    --------
    >>> model = build_agent("CartPole-v1")
    >>> model = train_agent(model, total_timesteps=50_000)
    """
    callbacks = []

    if eval_env_id is not None:
        save_path = Path(results_dir or "results") / "best_model"
        save_path.mkdir(parents=True, exist_ok=True)

        eval_env = DummyVecEnv(
            [lambda: make_env(eval_env_id, seed=0, record_stats=False)]
        )

        if reward_threshold is not None:
            stop_cb = StopTrainingOnRewardThreshold(
                reward_threshold=reward_threshold, verbose=1
            )
            eval_cb = EvalCallback(
                eval_env,
                best_model_save_path=str(save_path),
                eval_freq=eval_freq,
                callback_on_new_best=stop_cb,
                verbose=1,
            )
        else:
            eval_cb = EvalCallback(
                eval_env,
                best_model_save_path=str(save_path),
                eval_freq=eval_freq,
                verbose=0,
            )
        callbacks.append(eval_cb)

    model.learn(total_timesteps=total_timesteps, callback=callbacks or None)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_agent(
    model: BaseAlgorithm,
    env_id: str,
    n_eval_episodes: int = 20,
    seed: int = 123,
    deterministic: bool = True,
) -> tuple[float, float]:
    """Evaluate a trained agent over multiple episodes.

    Parameters
    ----------
    model:
        Trained SB3 algorithm instance.
    env_id:
        Gymnasium environment identifier.
    n_eval_episodes:
        Number of independent evaluation episodes.
    seed:
        Random seed for the evaluation environment (kept separate from
        training seed to avoid data leakage).
    deterministic:
        Whether to use the deterministic policy (recommended for evaluation).

    Returns
    -------
    tuple[float, float]
        ``(mean_reward, std_reward)`` over *n_eval_episodes* episodes.

    Examples
    --------
    >>> mean_r, std_r = evaluate_agent(model, "CartPole-v1", n_eval_episodes=20)
    >>> print(f"Mean reward: {mean_r:.2f} ± {std_r:.2f}")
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
    env_id: str,
    n_episodes: int = 30,
    seed: int = 123,
    deterministic: bool = True,
) -> np.ndarray:
    """Collect individual episode rewards for statistical analysis.

    Unlike :func:`evaluate_agent`, this function returns the *raw* reward
    array rather than summary statistics, enabling downstream statistical
    tests (e.g. Mann–Whitney U, bootstrap confidence intervals).

    Parameters
    ----------
    model:
        Trained SB3 algorithm instance.
    env_id:
        Gymnasium environment identifier.
    n_episodes:
        Number of episodes to collect rewards for.
    seed:
        Random seed for the evaluation environment.
    deterministic:
        Whether to use the deterministic policy.

    Returns
    -------
    numpy.ndarray
        1-D array of shape ``(n_episodes,)`` containing total rewards.

    Examples
    --------
    >>> rewards = collect_episode_rewards(model, "CartPole-v1", n_episodes=30)
    >>> rewards.shape
    (30,)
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
    """Persist a trained model to disk.

    Parameters
    ----------
    model:
        Trained SB3 algorithm instance.
    path:
        Destination file path (without ``.zip`` extension; SB3 adds it).

    Returns
    -------
    pathlib.Path
        Resolved path of the saved file (with ``.zip`` suffix).

    Examples
    --------
    >>> save_agent(model, "results/default_agent")
    PosixPath('results/default_agent.zip')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path.with_suffix(".zip")


def load_agent(path: str | Path, env_id: str) -> PPO:
    """Load a previously saved PPO model from disk.

    Parameters
    ----------
    path:
        Path to the saved ``.zip`` file (extension optional).
    env_id:
        Gymnasium environment identifier used to recreate the environment.

    Returns
    -------
    stable_baselines3.PPO
        Loaded model ready for evaluation or further training.

    Examples
    --------
    >>> model = load_agent("results/default_agent", "CartPole-v1")
    """
    env = DummyVecEnv([lambda: make_env(env_id, seed=42, record_stats=False)])
    model = PPO.load(str(path), env=env)
    return model
