import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.environment import FlappyBirdRewardShaping, get_env_info, make_env


class _FakeFlappy(gym.Env):
    """Tiny stand-in with a 12-float observation, to test the reward wrapper alone."""

    observation_space = spaces.Box(-1.0, 1.0, (12,), dtype=np.float64)
    action_space = spaces.Discrete(2)

    def __init__(self, terminated: bool, player_y: float = 0.5, top: float = 0.2, bottom: float = 0.8):
        self._terminated = terminated
        self._obs = np.zeros(12)
        self._obs[9], self._obs[4], self._obs[5] = player_y, top, bottom

    def reset(self, *, seed=None, options=None):
        return self._obs.copy(), {}

    def step(self, action):
        return self._obs.copy(), 0.1, self._terminated, False, {}


def test_crash_gives_fixed_penalty():
    env = FlappyBirdRewardShaping(_FakeFlappy(terminated=True))
    _, reward, terminated, _, _ = env.step(0)
    assert terminated and reward == -1.0


def test_no_distance_penalty_when_centred_in_the_gap():
    env = FlappyBirdRewardShaping(_FakeFlappy(terminated=False, player_y=0.5, top=0.2, bottom=0.8))
    _, reward, _, _, _ = env.step(0)
    assert reward == 0.1


def test_distance_to_gap_centre_is_penalised():
    centred = FlappyBirdRewardShaping(_FakeFlappy(False, player_y=0.5)).step(0)[1]
    off = FlappyBirdRewardShaping(_FakeFlappy(False, player_y=0.9)).step(0)[1]
    assert off < centred


def test_make_env_resets_and_steps():
    env = make_env(seed=0, record_stats=False)
    obs, _ = env.reset(seed=0)
    low, high = env.observation_space.low, env.observation_space.high
    tol = 1e-6  # flappy-bird-gymnasium can return 1.0000000000000002 (float rounding upstream)
    assert obs.shape == env.observation_space.shape
    assert np.all(obs >= low - tol) and np.all(obs <= high + tol)
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape
    assert isinstance(float(reward), float)
    env.close()


def test_get_env_info_has_the_documented_keys():
    info = get_env_info()
    assert {"env_id", "observation_space", "action_space"} <= info.keys()
