# rl-optuna-benchmark: PPO on Flappy Bird, tuned with Optuna

[![CI](https://github.com/zJosu/rl-optuna-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/zJosu/rl-optuna-benchmark/actions/workflows/ci.yml)

A small, honest benchmark: does tuning PPO's hyperparameters with **Optuna** actually beat the **Stable-Baselines3 defaults** on `FlappyBird-v0`, and can we tell with statistics instead of a single lucky run? The pipeline trains both agents, compares them with a bootstrap confidence interval and a Mann-Whitney U test, and logs runs to MLflow.

<p align="center"><img src="docs/agent_playing.gif" alt="A PPO agent playing Flappy Bird" width="200"></p>

*A trained default-PPO agent playing one episode (first 12 s of [`docs/default_ppo_episode.mp4`](docs/default_ppo_episode.mp4), score 101 in that recording).*

## Result of the stored run (and what it does and does not show)

Run in Google Colab (T4 GPU), seeds 42 (training) / 123 (evaluation), 30 evaluation episodes per agent. Optuna: 20 trials of 150,000 steps each; final agents: 200,000 steps each. Numbers come from the executed notebook [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

| Agent | Mean ± std | Median | 95 % bootstrap CI of the mean | Min – Max |
| :--- | :---: | :---: | :---: | :---: |
| Default PPO | 48.64 ± 24.66 | 48.65 | [39.68, 58.03] | 12.8 – 108.2 |
| Optuna-tuned PPO | 62.52 ± 63.19 | 38.45 | [41.07, 86.72] | 4.7 – 204.7 |

One-sided Mann-Whitney U test (H1: default < tuned): **U = 491, p = 0.73, not significant.**

**Reading it honestly:** the tuned agent has a higher mean, but its median is *lower*, its spread is much larger, and the confidence intervals overlap almost completely. With one training seed and 30 episodes there is **no evidence that tuning helped**. In the Optuna search itself, the best trial was trial #0 (the first, random one, 57.49); the next 19 never beat it and many scored around zero or below. The hyperparameter-importance chart (learning rate, clip range, gamma) is therefore indicative at best.

<p align="center"><img src="docs/comparison.png" alt="Box plot, violin plot and empirical CDF of both agents" width="900"></p>
<p align="center"><img src="docs/optuna_history.png" alt="Optuna optimisation history and hyperparameter importance" width="900"></p>

## Known limitations

- **"Reward" is the shaped reward, not pipes passed.** `src/environment.py` wraps the game with a reward-shaping wrapper (crash = -1, penalty proportional to the distance to the centre of the next gap), and every reported number includes it.
- **The wrapper likely reads the wrong observation entries.** `gym.make("FlappyBird-v0")` returns a **180-dimensional lidar** observation by default, while the wrapper (and older docs) assume the 12-float layout you get with `use_lidar=False`. With lidar, `obs[4]`, `obs[5]` and `obs[9]` are lidar rays, not pipe/bird positions. Fixing it means passing `use_lidar=False` (or indexing correctly) and **re-running the whole experiment**, so the numbers above would change.
- **The stored notebook outputs come from an earlier configuration** (20 trials, 200k steps). The code in the notebook now says 100 trials and 300k steps; those larger runs have not been executed yet, so no results are reported for them.
- One training seed per agent. A proper benchmark needs several seeds per agent.
- The Optuna objective trains for fewer steps (150k) than the final agents (200k).

## Quick start

```bash
git clone https://github.com/zJosu/rl-optuna-benchmark.git
cd rl-optuna-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # a few seconds: unit tests + a tiny end-to-end smoke test
```

Full comparison (a GPU helps; this takes a while):

```python
from src.comparison import run_comparison

results = run_comparison(total_timesteps=200_000, n_optuna_trials=20, n_eval_episodes=30)
print(results["summary"])
```

Or open `notebooks/analysis.ipynb` (made for Colab). Runs are tracked with MLflow: `mlflow ui --backend-store-uri file://$PWD/mlruns`.

## Technical decisions

| Decision | Why |
| :--- | :--- |
| **PPO (Stable-Baselines3, `MlpPolicy`)** | Robust on-policy algorithm with few sensitive knobs; a small MLP is enough for a vector observation. |
| **Optuna TPE sampler + Median pruner** | TPE models good/bad regions of the search space and beats random search with few trials; the pruner stops hopeless trials early to save compute. First 5 trials are random (`n_startup_trials`). |
| **Searched: learning rate, n_steps, batch size, epochs, gamma, GAE lambda, clip range, entropy coefficient** | The usual PPO sensitivity set. `batch_size` is capped at `n_steps` because SB3 requires it. |
| **Fixed seeds for training and evaluation** | Same environment seeds for both agents, so differences are not due to different games. |
| **Mann-Whitney U, not a t-test** | Episode rewards are heavy-tailed and far from normal (see the violin plot), so a rank-based test is safer. One-sided because the question is "is tuned better?". |
| **Bootstrap CI of the mean** | No distributional assumption; 2000 resamples, 95 %. |
| **Reward shaping** | Dense reward helps PPO learn faster on a sparse "pass a pipe" signal, at the cost of the limitation above. |
| **MLflow** | Keeps every run's hyperparameters and metrics comparable. |

## Project layout

```
src/
  environment.py    # env factory + reward-shaping wrapper
  agent.py          # PPO build / train / evaluate / save, MLflow callback
  optimization.py   # Optuna study, search space, pruning callback
  comparison.py     # bootstrap CI, Mann-Whitney test, plots, run_comparison()
notebooks/analysis.ipynb   # end-to-end run with outputs
tests/                     # pytest: statistics, wrapper, search space, smoke test
docs/                      # figures and demo used in this README
```

## Origin and authorship

This project was scaffolded with **GitHub Copilot's coding agent** (PR #1 and the commits "Add complete RL project…" and "Apply RL project structure…"). Afterwards I extended it: the Flappy Bird reward-shaping wrapper, MLflow tracking, Optuna pruning, and the Colab runs and notebook. The unit tests and the CI workflow were added later. The git history shows which commits come from which.

Because a large share of the original code was generated, no open-source licence is attached yet.
