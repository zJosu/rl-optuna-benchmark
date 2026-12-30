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
from gymnasium import Env, Wrapper
from gymnasium.wrappers import RecordEpisodeStatistics, TimeLimit
import numpy as np

# ---------------------------------------------------------------------------
# Custom Reward Shaping Wrapper
# ---------------------------------------------------------------------------

class FlappyBirdRewardShaping(Wrapper):
    """
    Custom reward shaping for Flappy Bird to encourage passing pipes.
    
    - Small constant reward (+0.1) for surviving each frame.
    - Distance penalty (-0.5) if the bird is far from the center of the next pipe gap.
    - Large penalty (-1.0) for crashing.
    - Standard reward (+1.0) for passing a pipe (handled by base env).
    """
    def __init__(self, env):
        super().__init__(env)
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Base environment gives +0.1 for surviving and +1.0 for passing a pipe.
        # We will modify the reward based on the observation.
        
        # Observation indices based on FlappyBird-v0:
        # obs[3]: next pipe horz dist
        # obs[4]: next top pipe vert pos
        # obs[5]: next bottom pipe vert pos
        # obs[9]: player vert pos
        
        player_y = obs[9]
        top_pipe_y = obs[4]
        bottom_pipe_y = obs[5]
        
        # Calculate the center of the gap
        gap_center = (top_pipe_y + bottom_pipe_y) / 2.0
        
        # Calculate distance from player to gap center
        distance_to_center = abs(player_y - gap_center)
        
        # Apply distance penalty (scaled down so it doesn't overpower survival)
        # The further away, the bigger the penalty. Max penalty around -0.5
        distance_penalty = -0.5 * distance_to_center
        
        # Apply crash penalty
        if terminated:
            reward = -1.0
        else:
            # Add our custom distance penalty to the base reward
            reward += distance_penalty
            
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Public configuration registry
# ---------------------------------------------------------------------------

# Default (and only) environment used throughout the project.
ENV_ID: str = "FlappyBird-v0"

# Episodes are truncated after this many steps so that a perfect agent
# cannot make an evaluation episode run forever.
DEFAULT_MAX_STEPS: int = 5000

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
    use_lidar: bool = False,
    max_episode_steps: int | None = DEFAULT_MAX_STEPS,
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
    # use_lidar=False gives the compact 12-float observation that the reward
    # shaping below assumes. The upstream default (use_lidar=True) is a
    # 180-dim lidar vector with a different layout.
    env = gym.make(env_id, render_mode=render_mode, use_lidar=use_lidar)
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

    # Apply custom reward shaping
    env = FlappyBirdRewardShaping(env)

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
    env = gym.make(env_id, use_lidar=False)
    info: dict = {
        "env_id": env_id,
        "observation_space": env.observation_space,
        "action_space": env.action_space,
    }
    info.update(ENV_CONFIGS.get(env_id, {}))
    env.close()
    return info
