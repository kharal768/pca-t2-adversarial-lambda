"""Wall-clock cost of Monte Carlo simulation, the Imhof evaluation and Lambda.

TEP-scale, 13 q values, 4 process realizations x 100 trials (400 trials per design), single process.
Absolute times are machine-dependent; the ratios are what the paper reports.

Inputs:  none.
Outputs: results/speedup_timing.json.
Paper:   Section 4.12, "Computational cost".
"""
import json
import time
import numpy as np

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from distribution_arl0 import predict
from paths import RESULTS_DIR

cfg = BENCHMARKS["TEP-scale"]
qs = [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 39, 52]
t_fit = t_lam = t_dist = t_mc = 0.0
for seed in range(4):
    L, Lc, ns = make_process(n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=seed)
    x_ic = sample_in_control(3000, L, Lc, ns, seed=100 + seed)
    x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=200 + seed)
    clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(
        np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)], epochs=300, adversarial=False)
    v = np.sign(clf.w)
    for q in qs:
        t0 = time.perf_counter(); ch = PCA_T2_Chart(q).fit(x_ic); h = ch.calibrate_limit(x_ic); t_fit += time.perf_counter() - t0
        U, S = ch.pca.components_.T, ch.score_cov_inv
        t0 = time.perf_counter(); a = U.T @ v; lam = 0.09 / 4 * (a @ S @ a + np.trace(S)); t_lam += time.perf_counter() - t0
        t0 = time.perf_counter(); predict(U, np.linalg.pinv(S), S, h, v, 0.30); t_dist += time.perf_counter() - t0
        t0 = time.perf_counter()
        [run_arl_trial(ch, h, L, Lc, ns, cfg, 0.30, clf.input_gradient, True, seed=300 + seed * 100000 + t * 1000) for t in range(100)]
        t_mc += time.perf_counter() - t0
    print(f"realization {seed}: MC cumulative {t_mc:.0f}s", flush=True)
res = {"designs": len(qs), "trials_per_design": 400, "mc_seconds": t_mc, "chart_fit_seconds": t_fit,
       "lambda_seconds": t_lam, "imhof_seconds": t_dist,
       "speedup_lambda_incl_fit": t_mc / (t_lam + t_fit), "speedup_lambda_fitted": t_mc / t_lam,
       "speedup_imhof_incl_fit": t_mc / (t_dist + t_fit)}
print({k: round(v, 4) for k, v in res.items()})
json.dump(res, open(RESULTS_DIR / "speedup_timing.json", "w"), indent=2)
