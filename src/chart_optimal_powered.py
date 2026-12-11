"""Paired, multi-realization test of the chart-optimal versus the classifier-derived attack.

For 8 process realizations, both directions are run on identical in-control observations and
identical masks (common random numbers), so per-trial run-length differences isolate the effect of
the direction. Budgets eps = 0.30 and 1.00; paired t-tests.

Inputs:  none.
Outputs: results/chart_optimal_powered_<bench>.json.
Paper:   Section 4.5.
Usage:   python chart_optimal_powered.py SECOM-scale|TEP-scale
"""
import json
import sys
import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from chart_optimal_attack import chart_optimal_direction, compute_A
from paths import RESULTS_DIR

N_REAL, N_TRIALS, EPS = 8, 100, [0.30, 1.00]
bench = sys.argv[1]; cfg = BENCHMARKS[bench]; q = cfg["n_latent"]
out = {"bench": bench, "q": q, "realizations": [], "by_eps": {}}
rl = {e: {"clf": [], "opt": []} for e in EPS}
for r in range(N_REAL):
    L, Lc, ns = make_process(n_features=cfg["n_features"], n_latent=q, rho=cfg["rho"], seed=r)
    x_ic = sample_in_control(3000, L, Lc, ns, seed=700 + r)
    x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=800 + r)
    clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(
        np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)], epochs=300, adversarial=False)
    ch = PCA_T2_Chart(q).fit(x_ic); h = ch.calibrate_limit(x_ic)
    U, S = ch.pca.components_.T, ch.score_cov_inv
    v_c, v_o = np.sign(clf.w), chart_optimal_direction(U, S)
    A_c, A_o, B = compute_A(U, S, v_c), compute_A(U, S, v_o), float(np.trace(S))
    out["realizations"].append({"A_clf": A_c, "A_opt": A_o, "B": B, "abs_cos": abs(float(v_c @ v_o)) / len(v_c)})
    for e in EPS:
        for key, v in (("clf", v_c), ("opt", v_o)):
            g = (lambda x, v=v: np.tile(v, (x.shape[0], 1)))
            rl[e][key].append([run_arl_trial(ch, h, L, Lc, ns, cfg, e, g, True,
                                             seed=900 + r * 100000 + t * 1000) for t in range(N_TRIALS)])
    print(f"{bench} realization {r}: A_clf={A_c:.2f} A_opt={A_o:.2f}", flush=True)

for e in EPS:
    c, o = np.array(rl[e]["clf"], float), np.array(rl[e]["opt"], float)
    d = (c - o).ravel()                                         # >0: chart-optimal alarms sooner
    lam_c = [e ** 2 / 4 * (z["A_clf"] + z["B"]) for z in out["realizations"]]
    lam_o = [e ** 2 / 4 * (z["A_opt"] + z["B"]) for z in out["realizations"]]
    real_diff = c.mean(1) - o.mean(1)
    res = {
        "arl0_clf": float(c.mean()), "arl0_opt": float(o.mean()),
        "rel_reduction": float(1 - o.mean() / c.mean()),
        "paired_t_p": float(stats.ttest_rel(c.ravel(), o.ravel()).pvalue),
        "wilcoxon_p": float(stats.wilcoxon(c.ravel(), o.ravel()).pvalue),
        "mean_diff": float(d.mean()), "diff_ci95": [float(d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                                                    float(d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d)))],
        "unpaired_welch_p": float(stats.ttest_ind(c.ravel(), o.ravel(), equal_var=False).pvalue),
        "realizations_opt_lower": int(np.sum(real_diff > 0)), "n_real": N_REAL,
        "lambda_clf_mean": float(np.mean(lam_c)), "lambda_opt_mean": float(np.mean(lam_o)),
        "corr_run_lengths": float(np.corrcoef(c.ravel(), o.ravel())[0, 1]),
    }
    out["by_eps"][str(e)] = res
    print(e, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
json.dump(out, open(RESULTS_DIR / f"chart_optimal_powered_{bench}.json", "w"), indent=2)
print("saved")
