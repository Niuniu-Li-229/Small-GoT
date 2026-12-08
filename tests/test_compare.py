import numpy as np
import pytest

from smallgot.training.compare import cluster_bootstrap, summarize, wilcoxon_signed_rank


def test_wilcoxon_detects_shift_and_symmetry():
    rng = np.random.default_rng(0)
    z, p, n = wilcoxon_signed_rank(rng.normal(1.0, 1.0, 200))
    assert z > 5 and p < 1e-6 and n == 200
    z, p, _ = wilcoxon_signed_rank(np.array([-3.0, -1.0, 1.0, 3.0]))
    assert z == pytest.approx(0.0) and p == pytest.approx(1.0)


def test_cluster_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    d = rng.normal(2.0, 1.0, 300)
    groups = [np.arange(i, 300, 6) for i in range(6)]
    lo, hi, p = cluster_bootstrap(d, groups, 2000, rng)
    assert lo < d.mean() < hi and p < 0.01
    lo, hi, p = cluster_bootstrap(d - d.mean(), groups, 2000, rng)
    assert lo < 0 < hi and p > 0.05


def test_summarize_reads_test_metrics(tmp_path):
    for seed, v in enumerate((4.0, 5.0)):
        run = tmp_path / "s1" / f"seed{seed}"
        run.mkdir(parents=True)
        (run / "test_metrics.json").write_text(f'{{"best_epoch": 3, "test_q9_l2_avg": {v}}}')
    lines = summarize(tmp_path)
    assert any("test_q9_l2_avg" in l and "4.500" in l for l in lines)
    assert any("S3: no finished seeds" in l for l in lines)


def test_horizon_errors_point_and_official():
    from smallgot.training.compare import horizon_errors

    err = np.arange(1.0, 7.0)  # waypoints 0.5 s ... 3 s
    np.testing.assert_allclose(horizon_errors(err, "point"), [2.0, 4.0, 6.0])
    np.testing.assert_allclose(horizon_errors(err, "official"), [1.5, 2.5, 3.5])
    with pytest.raises(ValueError):
        horizon_errors(err, "other")
