"""Monte Carlo sensitivity: dependence of the Lambda-ARL0 rank correlation and of ARL0 precision on
the number of trials and the number of q points.

Same setup as multiseed_full_doseresponse.py (4 process realizations, eps = 0.30, standard
classifier) on a dense 13-point q grid with 100 trials per realization (400 per point); sub-samples
of 25 / 50 / 100 trials per realization and the 6-point sub-grid are compared.

Inputs:  none.
Outputs: results/mc_sensitivity_<bench>.json.
Paper:   Section 4.10 and Table 6.
Usage:   python mc_sensitivity.py SECOM-scale|TEP-scale
"""
import json
import sys
import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from distribution_arl0 import predict
from paths import RESULTS_DIR

EPS = 0.30
N_SEEDS = 4
N_TRIALS = 100
GRID = {"SECOM-scale": [2, 4, 6, 8, 10, 12, 16, 20, 25, 35, 50, 75, 100],
        "TEP-scale": [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 39, 52]}
ORIG = {"SECOM-scale": [4, 8, 16, 25, 50, 100], "TEP-scale": [2, 5, 10, 13, 26, 52]}

bench = sys.argv[1]
cfg = BENCHMARKS[bench]
qs = GRID[bench]
rl = {q: np.zeros((N_SEEDS, N_TRIALS)) for q in qs}
lam = {q: [] for q in qs}
dist = {q: [] for q in qs}

for seed in range(N_SEEDS):
    L, Lc, ns = make_process(n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=seed)
    x_ic = sample_in_control(3000, L, Lc, ns, seed=100 + seed)
    x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=200 + seed)
    clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(
        np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)], epochs=300, adversarial=False)
    v = np.sign(clf.w)
    grad = clf.input_gradient
    for q in qs:
        ch = PCA_T2_Chart(n_components=q).fit(x_ic); h = ch.calibrate_limit(x_ic)
        U = ch.pca.components_.T; S_inv = ch.score_cov_inv
        a, l, _ = predict(U, np.linalg.pinv(S_inv), S_inv, h, v, EPS)
        lam[q].append(l); dist[q].append(a)
        # same seed scheme as multiseed_full_doseresponse.py; trials 0-24 reproduce it exactly
        rl[q][seed] = [run_arl_trial(ch, h, L, Lc, ns, cfg, EPS, grad, True, seed=300 + seed * 100000 + t * 1000)
                       for t in range(N_TRIALS)]
    print(f"{bench} seed {seed} done", flush=True)

out = {"bench": bench, "q_grid": qs, "orig_grid": ORIG[bench],
       "lambda": {q: float(np.mean(lam[q])) for q in qs},
       "dist_pred": {q: float(np.mean(dist[q])) for q in qs},
       "by_trials": {}}
for n in (25, 50, 100):
    m = {q: float(rl[q][:, :n].mean()) for q in qs}
    se = {q: float(rl[q][:, :n].std(ddof=1) / np.sqrt(N_SEEDS * n)) for q in qs}
    res = {"arl0": m, "rel_ci_halfwidth": {q: 1.96 * se[q] / m[q] for q in qs}}
    for name, grid in (("orig", ORIG[bench]), ("dense", qs)):
        r_l, p_l = stats.spearmanr([out["lambda"][q] for q in grid], [m[q] for q in grid])
        r_d, p_d = stats.spearmanr([out["dist_pred"][q] for q in grid], [m[q] for q in grid])
        res[f"rho_lambda_{name}"] = float(r_l); res[f"p_lambda_{name}"] = float(p_l)
        res[f"rho_dist_{name}"] = float(r_d); res[f"p_dist_{name}"] = float(p_d)
    out["by_trials"][str(n)] = res
    print(n, {k: round(v, 3) for k, v in res.items() if k.startswith(("rho", "p_"))},
          "median rel CI half-width", round(float(np.median(list(res["rel_ci_halfwidth"].values()))), 3))
json.dump(out, open(RESULTS_DIR / f"mc_sensitivity_{bench}.json", "w"), indent=2)
print("saved")
