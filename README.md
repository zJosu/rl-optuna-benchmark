# rl-optuna-benchmark: PPO on Flappy Bird, tuned with Optuna

[![CI](https://github.com/zJosu/rl-optuna-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/zJosu/rl-optuna-benchmark/actions/workflows/ci.yml)

A small, honest benchmark: does tuning PPO's hyperparameters with **Optuna** actually beat the **Stable-Baselines3 defaults** on `FlappyBird-v0`, and can we tell with statistics instead of a single lucky run? The final experiment trains both configurations on 20 independent seeds and compares them with a bootstrap confidence interval and a two-sided Mann-Whitney U test.

<p align="center"><img src="docs/agent_playing.gif" alt="A PPO agent playing Flappy Bird" width="200"></p>

*A trained default-PPO agent playing one episode (first 12 s of [`docs/default_ppo_episode.mp4`](docs/default_ppo_episode.mp4), score 101 in that recording; trained in the earlier lidar-observation experiment, see below).*


https://github.com/user-attachments/assets/a88ed64f-a14a-42ed-aeff-b2ccb9d1b00b


## Result: tuning made no measurable difference

Corrected experiment ([`scripts/run_multiseed.py`](scripts/run_multiseed.py), raw data in [`experiments/`](experiments/)):

- Observation: the compact 12-float vector (`use_lidar=False`) that the reward shaping was written for. Episodes are truncated at 5,000 steps.
- **Tuning once:** Optuna (TPE + median pruner), 40 trials of 150,000 steps, objective = mean **pipes passed** over 10 episodes (20 trials were pruned; best trial #30, 8.7 pipes).
- **Comparison:** 20 independent training seeds per configuration (default SB3 hyperparameters vs the tuned ones), 300,000 steps each, 30 evaluation episodes per run with deterministic actions on seeds not used for training. The unit of analysis is the **training run**, not the episode.

| | default PPO (20 runs) | tuned PPO (20 runs) |
| :--- | :---: | :---: |
| Pipes passed per episode, mean of run means | 4.68 | 4.74 |
| Median of run means | 4.10 | 4.53 |
| Difference tuned - default | **+0.07 pipes, 95 % bootstrap CI [-1.20, +1.37]** | |
| Two-sided Mann-Whitney U on run means | U = 205, **p = 0.90** | |

The same holds for the shaped return (+0.19, CI [-4.4, +4.9], p = 0.95) and for episode length (p = 0.84). **There is no evidence that the tuned hyperparameters beat the defaults**; the interval is wide enough to hide a difference of about one pipe in either direction.

<p align="center"><img src="docs/multiseed_comparison.png" alt="Per-run mean pipes passed for default and tuned PPO, and pooled episode histogram" width="900"></p>

Things worth saying plainly:

- Both agents are **weak** (about 4-5 pipes on average at 300k steps, a few runs reach 8-12). The earlier single-run numbers (about 50-60 "reward") looked much better only because they were a different metric (shaped reward, dominated by +0.1 per surviving frame) on a different observation.
- The search budget (150k steps per trial, 10 evaluation episodes) is small and noisy relative to the run-to-run variance, which is large: some default runs beat most tuned ones and vice versa. A bigger budget, a smaller search space or more evaluation episodes per trial could change the conclusion; this experiment was run once, as specified beforehand, and is reported as it came out.
- The tuned values (learning rate 4.1e-3, n_steps 1024, batch 512, gamma 0.94, clip 0.32) differ strongly from the defaults, so "tuning did nothing" is not because the search failed to move away from them.

**Side note (not part of the tuning comparison): training longer helps a lot.** The default PPO trained for 1.5M steps instead of 300k, on 3 seeds (the same seeds 0-2 as in the table above), evaluated with the same 30 deterministic episodes and the same 5,000-step cap, passes 22.7, 38.1 and 32.4 pipes on average (mean 31.1), against 4.7 for 20 seeds at 300k steps (4.1, 4.1 and 5.6 for those same three seeds). Only three seeds, evaluation episodes use a different seed than in the main experiment, and no tuned configuration is involved. Raw data: [`experiments/long_training.json`](experiments/long_training.json); reproduce with `python -m scripts.run_longtrain --seeds 3 --steps 1500000` (a few minutes per seed).

Reproduce (about 20 minutes on a laptop CPU):

```bash
python -m scripts.run_multiseed --trials 40 --tune-steps 150000 --seeds 20 --steps 300000 --episodes 30 --workers 3 --out results/rerun
python -m scripts.analyze_multiseed --out results/rerun
```

`--out` matters: the script resumes from the `tuning.json` and `runs.jsonl` it finds in the output directory, and the default (`experiments/`) already holds the finished published runs, so without it there is nothing left to do. Repeat the same command to resume an interrupted run. To recompute only the statistics and figures from the published runs, run `python -m scripts.analyze_multiseed` without arguments.

<details><summary>Earlier single-seed run (lidar observation, superseded)</summary>

The first version of this project ran in Google Colab with seeds 42 (training) / 123 (evaluation), 30 evaluation episodes, 20 Optuna trials of 150,000 steps, final agents of 200,000 steps, shaped reward as the metric ([`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)). Default PPO scored 48.64 ± 24.66 (median 48.65), tuned 62.52 ± 63.19 (median 38.45); one-sided Mann-Whitney p = 0.73, not significant. That experiment used the default 180-dimensional lidar observation while the reward shaping assumed the 12-float layout, so its numbers should not be compared with the table above.

<p align="center"><img src="docs/comparison.png" alt="Box plot, violin plot and empirical CDF of both agents (earlier run)" width="800"></p>
<p align="center"><img src="docs/optuna_history.png" alt="Optuna history and hyperparameter importance (earlier run)" width="800"></p>
</details>

## Known limitations

- Training budget is small (300k steps); agents are far from solving the game. Longer training would test a different question.
- The reward shaping is hand-made (crash = -1, penalty proportional to the distance to the gap centre). The tuning objective is pipes passed, so shaping is a training aid only.
- Evaluation is deterministic with 30 episodes per run; episodes of one run are correlated, which is why statistics are computed over runs.
- The notebook (`notebooks/analysis.ipynb`) still contains the earlier lidar experiment and has not been re-executed.

## Quick start

```bash
git clone https://github.com/zJosu/rl-optuna-benchmark.git
cd rl-optuna-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # a few seconds: unit tests + a tiny end-to-end smoke test
```

The earlier single-seed pipeline is still available from Python (a GPU helps; this takes a while). It compares one agent per configuration over episodes, with a one-sided test, so use the multi-seed scripts above for conclusions:

```python
from src.comparison import run_comparison

results = run_comparison(total_timesteps=200_000, n_optuna_trials=20, n_eval_episodes=30)
print(results["summary"])
```

`notebooks/analysis.ipynb` is the original exploratory run of that pipeline (made for Colab). Its runs are tracked with MLflow: `mlflow ui --backend-store-uri file://$PWD/mlruns`.

## Technical decisions

| Decision | Why |
| :--- | :--- |
| **PPO (Stable-Baselines3, `MlpPolicy`)** | Robust on-policy algorithm with few sensitive knobs; a small MLP is enough for a vector observation. |
| **Optuna TPE sampler + Median pruner** | TPE models good/bad regions of the search space and beats random search with few trials; the pruner stops hopeless trials early to save compute. The first 8 of the 40 trials are random (`n_startup_trials=8`). |
| **Searched: learning rate, n_steps, batch size, epochs, gamma, GAE lambda, clip range, entropy coefficient** | The usual PPO sensitivity set. `batch_size` is capped at `n_steps` because SB3 requires it. |
| **20 training seeds per configuration** | PPO varies a lot between runs, so the unit of analysis is the training run. Both configurations use the same 20 training seeds and are evaluated on the same episodes, with seeds not used for training. |
| **Mann-Whitney U, not a t-test** | With 20 run means per group there is no good reason to assume normality, so a rank-based test is safer. Two-sided, because tuning could also make the agent worse. |
| **Bootstrap CI of the difference in means** | No distributional assumption; runs are resampled within each group, 10,000 resamples, 95 %. |
| **Reward shaping** | Dense reward helps PPO learn faster on a sparse "pass a pipe" signal, at the cost of the limitation above. |
| **MLflow (single-seed pipeline)** | Keeps hyperparameters and metrics of each run comparable. The multi-seed scripts store plain JSON in `experiments/` instead, so the raw results are versioned with the code. |

## Project layout

```
src/
  environment.py    # env factory + reward-shaping wrapper
  agent.py          # PPO build / train / evaluate / save, MLflow callback
  optimization.py   # Optuna study, search space, pruning callback
  comparison.py     # bootstrap CI, Mann-Whitney test, plots, run_comparison()
  multiseed.py      # per-episode metrics (pipes passed), run-level statistics
scripts/            # run_multiseed.py (tune + 20 seeds), run_longtrain.py (default PPO, 1.5M steps), analyze_multiseed.py
experiments/        # tuning.json, runs.jsonl, config.json, summary.json (raw results)
notebooks/analysis.ipynb   # original exploratory run with outputs
tests/                     # pytest: statistics, wrapper, search space, smoke test
docs/                      # figures and demo used in this README
```

## Origin and authorship

This project was scaffolded with **GitHub Copilot's coding agent** (commits "Initial plan" and "Apply RL project structure from PR #1"). Afterwards I extended it: the Flappy Bird reward-shaping wrapper, MLflow tracking, Optuna pruning, and the Colab runs and notebook. The unit tests and the CI workflow were added later. The git history shows which commits come from which.

Because a large share of the original code was generated, no open-source licence is attached yet.
