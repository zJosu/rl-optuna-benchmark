"""
environment.py
==============
Utilities for creating and configuring the **Flappy Bird** Gymnasium
environment used in the RL optimisation pipeline.

The project relies on ``flappy-bird-gymnasium`` which exposes two variants:

- ``FlappyBird-v0`` — *simple* observation based on a fixed-length vector
  of distances / velocities (12 floats).  Fast to train and stable.
- ``FlappyBird-rgb-v0`` — pixel-based observation (RGB image).

We use the **simple** variant exclusively so that a lightweight MLP policy
is sufficient and training finishes in a reasonable time.

Usage example
-------------
>>> from src.environment import make_env, get_env_info
>>> env = make_env()
>>> obs, info = env.reset()
>>> obs.shape
(12,)
"""

from __future__ import annotations

import flappy_bird_gymnasium  # noqa: F401  (registers the envs)
import gymnasium as gym
from gymnasium import Env
from gymnasium.wrappers import RecordEpisodeStatistics


# ---------------------------------------------------------------------------
# Public configuration registry
# ---------------------------------------------------------------------------

# Default (and only) environment used throughout the project.
ENV_ID: str = "FlappyBird-v0"

ENV_CONFIGS: dict[str, dict] = {
    "FlappyBird-v0": {
        "description": (
            "Flappy Bird (simple / vector observations).  The bird must "
            "navigate through gaps between pipes.  Reward = +0.1 per frame "
            "alive and +1.0 per pipe passed."
        ),
        "max_episode_steps": None,  # episode ends on collision
        "reward_threshold": None,   # no official threshold
    },
}


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def make_env(
    env_id: str = ENV_ID,
    seed: int = 42,
    record_stats: bool = True,
    render_mode: str | None = None,
) -> Env:
    """Create the Flappy Bird Gymnasium environment with optional wrappers.

    Parameters
    ----------
    env_id:
        Registered Gymnasium identifier.  Defaults to ``FlappyBird-v0``.
    seed:
        Random seed forwarded to ``env.reset(seed=…)``.
    record_stats:
        If ``True``, wrap the environment with
        :class:`~gymnasium.wrappers.RecordEpisodeStatistics`.
    render_mode:
        ``"human"``, ``"rgb_array"`` or ``None`` (headless).

    Returns
    -------
    gymnasium.Env
        Ready-to-use environment instance.
    """
    env = gym.make(env_id, render_mode=render_mode)

    if record_stats:
        env = RecordEpisodeStatistics(env)

    env.reset(seed=seed)
    return env


def make_vec_env_fn(env_id: str = ENV_ID, seed: int = 42):
    """Return a *thunk* that builds a seeded environment (SB3 compatible).

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.
    seed:
        Random seed.

    Returns
    -------
    Callable[[], gymnasium.Env]
    """

    def _thunk() -> Env:
        return make_env(env_id, seed=seed, record_stats=False)

    return _thunk


def get_env_info(env_id: str = ENV_ID) -> dict:
    """Return metadata about the Flappy Bird environment.

    Parameters
    ----------
    env_id:
        Gymnasium environment identifier.

    Returns
    -------
    dict
        Keys include ``env_id``, ``observation_space``, ``action_space``
        and anything from :data:`ENV_CONFIGS`.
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
