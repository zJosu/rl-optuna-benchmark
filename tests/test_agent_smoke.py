"""Very small end-to-end smoke test: build, train a few hundred steps, evaluate."""
import numpy as np

from src.agent import build_agent, collect_episode_rewards, evaluate_agent, load_agent, save_agent

TINY = {"n_steps": 64, "batch_size": 64, "n_epochs": 1}


def test_build_train_evaluate_and_roundtrip(tmp_path):
    model = build_agent(hyperparams=TINY, seed=0)
    model.learn(total_timesteps=128)

    mean_r, std_r = evaluate_agent(model, n_eval_episodes=2, seed=0)
    assert np.isfinite(mean_r) and np.isfinite(std_r)

    rewards = collect_episode_rewards(model, n_episodes=2, seed=0)
    assert rewards.shape == (2,)

    path = save_agent(model, tmp_path / "ppo")
    reloaded = load_agent(path)
    assert reloaded.policy is not None
