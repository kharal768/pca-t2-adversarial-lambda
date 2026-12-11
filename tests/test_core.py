"""Unit and validation tests for the core machinery.

Run from the repository root with:  python -m pytest -q tests      (or:  python tests/test_core.py)

Each test guards a property the reported numbers depend on: the run-length estimator against
geometric theory, disjoint seed windows, the run-length cap, deterministic PCA, the closed-form
Lambda against Monte Carlo, the Imhof evaluation, within-chart monotonicity (Proposition 1) and
independence of the attack mask from the sensor values.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS, N_INCONTROL_RUN
from distribution_arl0 import imhof_sf, predict

CFG = BENCHMARKS["TEP-scale"]


def _process(seed=1):
    return make_process(n_features=CFG["n_features"], n_latent=CFG["n_latent"], rho=CFG["rho"], seed=seed)


class _ExactChart:
    """Full-dimensional T2 chart with the TRUE in-control covariance (no estimation error)."""
    def __init__(self, cov):
        self.cov_inv = np.linalg.inv(cov)

    def statistic(self, x):
        return np.einsum("ij,jk,ik->i", x, self.cov_inv, x)


def test_arl_estimator_matches_geometric_theory():
    """With known parameters and the exact chi-square limit, simulated ARL0 must equal 1/alpha = 370.4."""
    L, Lc, ns = _process()
    cov = L @ Lc @ L.T + np.diag(ns ** 2)
    h = stats.chi2.ppf(1 - 0.0027, CFG["n_features"])
    rl = np.array([run_arl_trial(_ExactChart(cov), h, L, Lc, ns, CFG, 0.0, None, True, seed=50_000 + t)
                   for t in range(400)])
    se = rl.std(ddof=1) / np.sqrt(len(rl))
    assert abs(rl.mean() - 1 / 0.0027) < 3 * se, (rl.mean(), se)


def test_seed_windows_do_not_overlap():
    """Each trial's per-sample seeds must be disjoint from every other trial's."""
    def window(trial_seed):
        return set(range(trial_seed * 100000 + 1, trial_seed * 100000 + N_INCONTROL_RUN + 1))
    wins = [window(9000 + t) for t in range(100)] + [window(300 + s * 100000 + t * 1000) for s in range(4) for t in range(25)]
    union = set().union(*wins)
    assert len(union) == sum(len(w) for w in wins)


def test_run_length_cap_far_above_reported_means():
    """The run-length cap must be at least 6x the largest mean ARL0 reported (~500)."""
    assert N_INCONTROL_RUN >= 6 * 500


def test_phase1_limit_has_nominal_exceedance():
    L, Lc, ns = _process()
    x = sample_in_control(3000, L, Lc, ns, seed=11)
    ch = PCA_T2_Chart(5).fit(x)
    rate = np.mean(ch.statistic(x) > ch.calibrate_limit(x))
    assert abs(rate - 0.0027) < 0.001


def test_pca_is_deterministic():
    """PCA must be deterministic: two fits must agree exactly."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1024, 446))
    a, b = PCA_T2_Chart(125).fit(x), PCA_T2_Chart(125).fit(x)
    assert np.array_equal(a.statistic(x[:50]), b.statistic(x[:50]))


def test_linear_classifier_attack_direction_is_sign_w():
    L, Lc, ns = _process()
    x = sample_in_control(2000, L, Lc, ns, seed=3)
    clf = RobustLogisticClassifier(CFG["n_features"], seed=2).fit(x, (x[:, 0] > 0).astype(float), epochs=50)
    g = np.sign(clf.input_gradient(x[:200]))
    assert np.all(g == np.sign(clf.w))


def test_lambda_closed_form_matches_monte_carlo():
    """Closed-form Lambda against a direct Monte Carlo estimate of E[Delta' Sigma_s^-1 Delta], several pi."""
    L, Lc, ns = _process()
    x = sample_in_control(3000, L, Lc, ns, seed=11)
    ch = PCA_T2_Chart(5).fit(x)
    U, S = ch.pca.components_.T, ch.score_cov_inv
    v = np.sign(np.random.default_rng(1).standard_normal(CFG["n_features"]))
    a = U.T @ v; A, B = a @ S @ a, np.trace(S); eps = 0.3
    rng = np.random.default_rng(2)
    for pi in (0.1, 0.5):
        D = (eps * v * (rng.random((200_000, len(v))) < pi)) @ U
        mc = np.mean(np.einsum("ij,jk,ik->i", D, S, D))
        assert abs(mc / (eps ** 2 * (pi ** 2 * A + pi * (1 - pi) * B)) - 1) < 0.01


def test_imhof_against_exact_and_monte_carlo():
    assert abs(imhof_sf(stats.chi2.ppf(0.9973, 8), np.ones(8), np.zeros(8)) - 0.0027) < 1e-6
    rng = np.random.default_rng(0)
    lam, b, h = rng.uniform(0.5, 3, 10), rng.normal(0, 0.6, 10), 40.0
    z = rng.standard_normal((1_000_000, 10))
    mc = np.mean(((z + b) ** 2 * lam).sum(1) > h)
    assert abs(imhof_sf(h, lam, b) - mc) < 4 * np.sqrt(mc * (1 - mc) / 1e6)


def test_proposition1_within_chart_monotonicity():
    """Distribution-based ARL0 strictly decreasing and Lambda strictly increasing in eps."""
    L, Lc, ns = _process()
    x = sample_in_control(3000, L, Lc, ns, seed=11)
    ch = PCA_T2_Chart(5).fit(x); h = ch.calibrate_limit(x)
    U, S = ch.pca.components_.T, ch.score_cov_inv
    v = np.sign(np.random.default_rng(1).standard_normal(CFG["n_features"]))
    res = [predict(U, np.linalg.pinv(S), S, h, v, e) for e in (0.0, 0.2, 0.4, 0.6, 0.8)]
    arl = [r[0] for r in res]; lam = [r[1] for r in res]
    assert all(a > b for a, b in zip(arl, arl[1:])) and all(a < b for a, b in zip(lam, lam[1:]))


def test_attack_mask_independent_of_sensor_noise():
    """The mask generator reuses the observation seed; verify no measurable dependence."""
    L, Lc, ns = _process()
    X, M = [], []
    for s in range(5000):
        seed = 9000 * 100000 + s + 1
        X.append(sample_in_control(1, L, Lc, ns, seed=seed)[0])
        M.append(np.random.default_rng(seed).random(CFG["n_features"]) < 0.5)
    X, M = np.array(X), np.array(M, float)
    r = np.array([np.corrcoef(X[:, j], M[:, j])[0, 1] for j in range(X.shape[1])])
    assert np.max(np.abs(r)) < 4 / np.sqrt(len(X))


if __name__ == "__main__":
    import inspect, sys, time
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for n, f in tests:
        t0 = time.perf_counter()
        try:
            f(); print(f"PASS  {n}  ({time.perf_counter() - t0:.1f}s)")
        except AssertionError as e:
            failed += 1; print(f"FAIL  {n}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed"); sys.exit(failed)
