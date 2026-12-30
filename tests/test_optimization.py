import optuna

from src.optimization import _sample_ppo_params


def test_sampled_params_are_valid_for_ppo():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen = []

    def objective(trial):
        seen.append(_sample_ppo_params(trial))
        return 0.0

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=50)

    expected = {"learning_rate", "n_steps", "batch_size", "n_epochs",
                "gamma", "gae_lambda", "clip_range", "ent_coef"}
    for p in seen:
        assert set(p) == expected
        assert p["batch_size"] <= p["n_steps"]  # required by SB3
        assert 1e-5 <= p["learning_rate"] <= 1e-2
        assert 0.90 <= p["gamma"] <= 0.9999
        assert 0.1 <= p["clip_range"] <= 0.4
