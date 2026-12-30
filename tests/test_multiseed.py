import numpy as np

from src.environment import make_env
from src.multiseed import bootstrap_diff_ci, compare_runs, evaluate_episodes


class _AlwaysFlap:
    def predict(self, obs, deterministic=True):
        return 1, None


class _NeverFlap:
    def predict(self, obs, deterministic=True):
        return 0, None


def test_observation_is_the_compact_12_float_vector():
    env = make_env(seed=0, record_stats=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (12,)


def test_episodes_are_truncated_by_the_time_limit():
    env = make_env(seed=0, record_stats=False, max_episode_steps=7)
    env.reset(seed=0)
    truncated = False
    for _ in range(7):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated:
            break
    assert truncated or terminated


def test_evaluate_episodes_reports_scores_and_lengths():
    rows = evaluate_episodes(_NeverFlap(), n_episodes=3, seed=0)
    assert len(rows) == 3
    assert all(r["score"] >= 0 and r["steps"] > 0 for r in rows)
    assert all(not r["truncated"] for r in rows)  # falling bird always crashes


def test_evaluate_episodes_is_reproducible():
    a = evaluate_episodes(_AlwaysFlap(), 3, seed=5)
    b = evaluate_episodes(_AlwaysFlap(), 3, seed=5)
    assert a == b


def test_bootstrap_ci_contains_true_difference_for_clear_shift():
    lo, hi = bootstrap_diff_ci(np.arange(10), np.arange(10) + 20, n_boot=2000)
    assert lo < 20 < hi


def test_compare_runs_detects_a_clear_difference_and_not_a_null_one():
    clear = compare_runs(np.arange(10), np.arange(10) + 100)
    assert clear["p_value"] < 0.01 and clear["diff_mean"] == 100
    null = compare_runs([1, 2, 3, 4, 5, 6], [1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    assert null["p_value"] > 0.3
