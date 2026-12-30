import numpy as np

from src.comparison import bootstrap_ci, mann_whitney_test


def test_bootstrap_ci_of_constant_data_is_degenerate():
    lo, hi = bootstrap_ci(np.full(20, 5.0))
    assert lo == hi == 5.0


def test_bootstrap_ci_contains_the_mean_and_is_ordered():
    rng = np.random.default_rng(1)
    data = rng.normal(50, 10, size=40)
    lo, hi = bootstrap_ci(data)
    assert lo < data.mean() < hi


def test_bootstrap_ci_is_reproducible_for_the_same_seed():
    data = np.arange(30, dtype=float)
    assert bootstrap_ci(data, seed=3) == bootstrap_ci(data, seed=3)


def test_mann_whitney_detects_a_clear_improvement():
    rng = np.random.default_rng(0)
    worse = rng.normal(10, 2, size=30)
    better = rng.normal(30, 2, size=30)
    result = mann_whitney_test(worse, better, alternative="less")
    assert result["p_value"] < 0.001


def test_mann_whitney_gives_no_evidence_when_the_first_sample_is_better():
    rng = np.random.default_rng(0)
    better = rng.normal(30, 2, size=30)
    worse = rng.normal(10, 2, size=30)
    # H1 is "A < B"; here A is clearly larger, so the p-value must be close to 1
    assert mann_whitney_test(better, worse, alternative="less")["p_value"] > 0.99
