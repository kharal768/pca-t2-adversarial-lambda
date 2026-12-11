"""Supplementary implementation checks.

(1) Training time, mean +/- SD over 5 repeated runs (standard / FGSM / PGD).
(2) Lambda versus Monte Carlo wall-clock on the six-point TEP-scale q-sweep, 25 trials per point.
(3) Run-length normality: Shapiro-Wilk, skewness, Welch t versus Mann-Whitney U on the single-seed
    SECOM-scale sweep at eps = 0.30 (standard versus FGSM), same seeds as ablation_study.py.
(4) Mask-fraction generalization of Lambda: eps^2 [pi^2 A + pi (1 - pi) B] versus a direct Monte
    Carlo estimate of E[Delta' Sigma_s^-1 Delta] for pi in {0.05, 0.1, 0.2, 0.5}.
Timings are machine-dependent.

Inputs:  none.
Outputs: results/supplementary_checks.json.
Paper:   Supplementary Sections S3 and S5 and Table S2.
"""
import json
import time
import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, build_classifier_grad_fn, BENCHMARKS
from paths import RESULTS_DIR

EPS = 0.30
out = {}


def setup(bench_name):
    cfg = BENCHMARKS[bench_name]
    loadings, latent_cov, noise_scale = make_process(
        n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1)
    x_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=11)
    x_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale, shift_mag=cfg["shift_mag"], seed=12)
    X = np.vstack([x_ic, x_ooc]); y = np.r_[np.zeros(len(x_ic)), np.ones(len(x_ooc))]
    return cfg, loadings, latent_cov, noise_scale, x_ic, X, y


# (1) training time, 5 repeats
timing = {}
for bench in BENCHMARKS:
    cfg, L, Lc, ns, x_ic, X, y = setup(bench)
    timing[bench] = {}
    for name, kw in [("standard", dict(adversarial=False)),
                     ("fgsm", dict(adversarial=True, method="fgsm", epsilon=0.3)),
                     ("pgd", dict(adversarial=True, method="pgd", epsilon=0.3, pgd_steps=7))]:
        ts = []
        for rep in range(5):
            clf = RobustLogisticClassifier(cfg["n_features"], seed=2)
            t0 = time.perf_counter(); clf.fit(X, y, epochs=300, **kw); ts.append(time.perf_counter() - t0)
        timing[bench][name] = {"mean_s": float(np.mean(ts)), "sd_s": float(np.std(ts, ddof=1))}
    print(bench, {k: f"{v['mean_s']:.2f}+/-{v['sd_s']:.2f}" for k, v in timing[bench].items()})
out["training_time"] = timing

# (2) Lambda vs Monte Carlo wall-clock, TEP-scale, six q values, 25 trials/point
bench = "TEP-scale"
cfg, L, Lc, ns, x_ic, X, y = setup(bench)
clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(X, y, epochs=300, adversarial=False)
grad_fn = build_classifier_grad_fn(clf)
q_values = [2, 5, 10, 13, 26, 52]
charts = {q: PCA_T2_Chart(n_components=q).fit(x_ic) for q in q_values}
limits = {q: charts[q].calibrate_limit(x_ic) for q in q_values}
v = np.sign(clf.input_gradient(x_ic[:1])).ravel()

t0 = time.perf_counter()
for q in q_values:
    [run_arl_trial(charts[q], limits[q], L, Lc, ns, cfg, EPS, grad_fn, True, seed=700000 + t * 10000)
     for t in range(25)]
t_mc = time.perf_counter() - t0

t0 = time.perf_counter()
lams = {}
for q in q_values:
    U = charts[q].pca.components_.T; S = charts[q].score_cov_inv; a = U.T @ v
    lams[q] = EPS ** 2 / 4 * (a @ S @ a + np.trace(S))
t_lam = time.perf_counter() - t0
out["lambda_vs_mc_timing"] = {"mc_seconds": t_mc, "lambda_seconds": t_lam, "speedup": t_mc / t_lam,
                              "note": "Lambda timed from already-fitted chart and classifier parameters"}
print(f"MC {t_mc:.2f}s, Lambda {t_lam*1e3:.2f}ms, speedup {t_mc/t_lam:.0f}x")

# (3) normality check on the single-seed SECOM sweep, eps=0.30
bench = "SECOM-scale"
cfg, L, Lc, ns, x_ic, X, y = setup(bench)
chart = PCA_T2_Chart(n_components=8).fit(x_ic); lim = chart.calibrate_limit(x_ic)
dists = {}
for name, kw in [("standard", dict(adversarial=False)), ("fgsm", dict(adversarial=True, method="fgsm", epsilon=0.3))]:
    c = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(X, y, epochs=300, **kw)
    g = build_classifier_grad_fn(c)
    dists[name] = [run_arl_trial(chart, lim, L, Lc, ns, cfg, EPS, g, True, seed=9000 + t) for t in range(100)]
sw = stats.shapiro(dists["standard"])
out["normality_check"] = {
    "condition": "SECOM-scale, reduced PCA q=8, eps=0.30, standard vs FGSM, n=100 each",
    "means": {k: float(np.mean(d)) for k, d in dists.items()},
    "shapiro_W": float(sw.statistic), "shapiro_p": float(sw.pvalue),
    "skewness": float(stats.skew(dists["standard"])),
    "welch_p": float(stats.ttest_ind(dists["standard"], dists["fgsm"], equal_var=False).pvalue),
    "mannwhitney_p": float(stats.mannwhitneyu(dists["standard"], dists["fgsm"]).pvalue),
}
print(out["normality_check"])

# (4) mask-fraction generalization of Lambda
U = chart.pca.components_.T; S = chart.score_cov_inv
c = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(X, y, epochs=300, adversarial=False)
v = np.sign(c.input_gradient(x_ic[:1])).ravel(); a = U.T @ v
A = float(a @ S @ a); B = float(np.trace(S))
rng = np.random.default_rng(0); pi_res = {}
for pi in [0.05, 0.10, 0.20, 0.50]:
    m = rng.random((200000, len(v))) < pi
    D = (EPS * v * m) @ U
    mc = float(np.mean(np.einsum("ij,jk,ik->i", D, S, D)))
    closed = EPS ** 2 * (pi ** 2 * A + pi * (1 - pi) * B)
    pi_res[str(pi)] = {"closed_form": closed, "monte_carlo": mc, "ratio": mc / closed}
out["mask_fraction_check"] = {"A": A, "B": B, "results": pi_res}
print({k: round(r["ratio"], 4) for k, r in pi_res.items()})

json.dump(out, open(RESULTS_DIR / "supplementary_checks.json", "w"), indent=2)
print("Saved supplementary_checks.json")
