# RL-Environment-Analysis — Flappy Bird

**Reinforcement Learning for Flappy Bird** — PPO training, Optuna hyperparameter tuning, and statistical comparison using `flappy-bird-gymnasium`.

## Overview

This project implements a complete RL pipeline for the **Flappy Bird** game:

- **flappy-bird-gymnasium** (`FlappyBird-v0`) — 12-dimensional vector observation (bird/pipe coordinates).
- **Stable-Baselines3 PPO** as the RL algorithm (`MlpPolicy`).
- **Optuna** (TPE sampler + Median pruner) for automated hyperparameter search.
- **SciPy / NumPy** for statistical comparison (Mann–Whitney U test, bootstrap CIs).

## Directory Structure

```
RL-Environment-Analysis/
├── src/
│   ├── __init__.py          # Package initialisation
│   ├── environment.py       # FlappyBird-v0 environment factory & utilities
│   ├── agent.py             # PPO agent construction, training & evaluation
│   ├── optimization.py      # Optuna hyperparameter optimisation pipeline
│   └── comparison.py        # Default vs Optimized statistical comparison
├── notebooks/
│   └── analysis.ipynb       # Interactive end-to-end analysis notebook
├── results/                 # Auto-generated: models, CSV, plots
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** A CUDA-capable GPU is optional but recommended for faster training.
> The code runs on CPU by default.

## Quick Start

### Run the full comparison pipeline

```python
from src.comparison import run_comparison

results = run_comparison(
    total_timesteps=200_000,
    n_optuna_trials=20,
    n_eval_episodes=30,
)
print(results["summary"])
```

### Explore interactively

Open `notebooks/analysis.ipynb` in Jupyter / Colab:

```bash
jupyter lab notebooks/analysis.ipynb
```

The notebook includes video visualisation of the agent playing Flappy Bird and side-by-side comparison frames.

## Modules

### `src/environment.py`
Creates and configures the Flappy Bird environment.

| Function | Description |
|---|---|
| `make_env(env_id, seed, ...)` | Create a seeded FlappyBird-v0 environment |
| `make_vec_env_fn(env_id, seed)` | Return a thunk for SB3 vectorized environments |
| `get_env_info(env_id)` | Return metadata (spaces, obs description) |

### `src/agent.py`
Thin wrapper around SB3 PPO for experiment-friendly agent management.

| Function | Description |
|---|---|
| `build_agent(env_id, hyperparams, seed)` | Construct a PPO agent |
| `train_agent(model, total_timesteps, ...)` | Train the agent |
| `evaluate_agent(model, env_id, n_eval_episodes)` | Returns `(mean, std)` reward |
| `collect_episode_rewards(model, env_id, n_episodes)` | Returns raw reward array |
| `save_agent / load_agent` | Persist / restore models |

### `src/optimization.py`
Optuna hyperparameter search for PPO on Flappy Bird.

| Function | Description |
|---|---|
| `run_optimization(env_id, n_trials, ...)` | Run full Optuna study |
| `get_optimization_importance(study)` | fANOVA hyperparameter importance |

**Search space:**

| Hyperparameter | Range |
|---|---|
| `learning_rate` | [1e-5, 1e-2] log-uniform |
| `n_steps` | {512, 1024, 2048, 4096} |
| `batch_size` | {64, 128, 256, 512} |
| `n_epochs` | [3, 15] |
| `gamma` | [0.90, 0.9999] |
| `gae_lambda` | [0.90, 0.999] |
| `clip_range` | [0.1, 0.4] |
| `ent_coef` | [1e-8, 0.05] log-uniform |

### `src/comparison.py`
Statistical comparison between Default and Optimized agents.

| Function | Description |
|---|---|
| `run_comparison(env_id, ...)` | Full end-to-end comparison pipeline |
| `bootstrap_ci(data, n_bootstrap, ci)` | Bootstrap confidence interval |
| `mann_whitney_test(rewards_a, rewards_b)` | Non-parametric significance test |
| `plot_comparison(...)` | Box, violin, and CDF plots |

## Results

After running the comparison, the `results/` directory contains:

- `default_agent.zip` — Saved Default PPO model
- `optimized_agent.zip` — Saved Optimized PPO model
- `best_hyperparams.json` — Best Optuna hyperparameters
- `comparison_summary_*.csv` — Summary statistics table
- `comparison_*.png` — Box / violin / CDF comparison plot
- `optuna_analysis.png` — Optimization history & importance plot
- `visual_comparison_flappy.png` — Side-by-side frame snapshots
- `ppo_*_optimisation_trials.csv` — All Optuna trial results
- `ppo_*_optimisation_best_params.txt` — Human-readable best params

## Code Quality

- **PEP 8** compliant
- **Type hints** throughout (`from __future__ import annotations`)
- **Docstrings** on all public functions (NumPy-style)
- **Inline comments** explaining key design decisions
