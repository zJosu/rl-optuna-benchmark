"""
environment.py
==============
Utilities for creating and configuring Gymnasium environments used in
the RL optimization pipeline.

Supported environments
----------------------
- CartPole-v1      : Classic control, small discrete-action space.
- LunarLander-v2   : Harder continuous / discrete landing task.

Usage example
-------------
>>> from src.environment import make_env, ENV_CONFIGS
>>> env = make_env("CartPole-v1")
>>> obs, info = env.reset()
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium import Env
from gymnasium.wrappers import RecordEpisodeStatistics


# ---------------------------------------------------------------------------
# Public configuration registry
# ---------------------------------------------------------------------------

ENV_CONFIGS: dict[str, dict] = {
    "CartPole-v1": {
        "description": "Balance a pole on a cart. Episode ends at 500 steps.",
        "max_episode_steps": 500,
        "reward_threshold": 475.0,
    },
    "LunarLander-v2": {
        "description": "Land a rocket between two flags.",
        "max_episode_steps": 1000,
        "reward_threshold": 200.0,
    },
}


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def make_env(
    env_id: str = "CartPole-v1",
    seed: int = 42,
    record_stats: bool = True,
    render_mode: str | None = None,
) -> Env:
    """Create a Gymnasium environment with optional wrappers.

    Parameters
    ----------
    env_id:
        Registered Gymnasium environment identifier.
    seed:
        Random seed for reproducibility.
    record_stats:
        Wrap the environment with :class:`~gymnasium.wrappers.RecordEpisodeStatistics`
        so episode returns and lengths are available via ``info["episode"]``.
    render_mode:
        Render mode forwarded to ``gym.make`` (e.g. ``"human"`` or ``"rgb_array"``).
        Pass ``None`` for headless operation.

    Returns
    -------
    gymnasium.Env
        Configured environment instance ready for interaction.

    Raises
    ------
    ValueError
        If *env_id* is not registered in Gymnasium.

    Examples
    --------
    >>> env = make_env("CartPole-v1", seed=0)
    >>> obs, info = env.reset()
    >>> obs.shape
    (4,)
    """
    if env_id not in gym.envs.registry:
        raise ValueError(
            f"Unknown environment '{env_id}'. "
            f"Available: {list(gym.envs.registry.keys())[:10]} ..."
        )

    env = gym.make(env_id, render_mode=render_mode)

    if record_stats:
        env = RecordEpisodeStatistics(env)

    env.reset(seed=seed)
    return env


def make_vec_env_fn(env_id: str = "CartPole-v1", seed: int = 42):
    """Return a *thunk* (zero-argument callable) that builds a seeded environment.

    Stable-Baselines3 ``make_vec_env`` and similar utilities expect a thunk
    rather than an environment instance.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.
    seed:
        Base random seed; each parallel environment receives ``seed + index``.

    Returns
    -------
    Callable[[], gymnasium.Env]
        A zero-argument factory function.

    Examples
    --------
    >>> from stable_baselines3.common.env_util import make_vec_env
    >>> vec_env = make_vec_env(make_vec_env_fn("CartPole-v1"), n_envs=4)
    """

    def _thunk() -> Env:
        return make_env(env_id, seed=seed, record_stats=False)

    return _thunk


def get_env_info(env_id: str = "CartPole-v1") -> dict:
    """Return basic metadata about a Gymnasium environment.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.

    Returns
    -------
    dict
        Dictionary containing ``observation_space``, ``action_space``, and
        extra entries from :data:`ENV_CONFIGS` when available.

    Examples
    --------
    >>> info = get_env_info("CartPole-v1")
    >>> info["action_space"]
    Discrete(2)
    """
    env = gym.make(env_id)
    info: dict = {
        "env_id": env_id,
        "observation_space": env.observation_space,
        "action_space": env.action_space,
    }
    info.update(ENV_CONFIGS.get(env_id, {}))
    env.close()
    return info
