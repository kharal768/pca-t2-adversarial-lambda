"""Ablation of chart dimension versus classifier training, with confidence intervals and timing.

For each benchmark: reduced (q = k) and full-dimensional (q = p) charts crossed with standard,
FGSM- and PGD-trained classifiers at eps = 0.30, plus a single-seed ARL0 sweep over
eps in {0, 0.30, 0.50} with 95% CIs and Welch t-tests, and training/inference times.

Inputs:  none.
Outputs: results/ablation_results.json (or ablation_results_<bench>.json with a benchmark argument).
Paper:   Section 4.1; Supplementary Fig. S1; input to distribution_arl0.py.
Usage:   python ablation_study.py [SECOM-scale|TEP-scale]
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

N_TRIALS = 100
EPSILONS = [0.0, 0.30, 0.50]


def ci95(vals):
    vals = np.asarray(vals, dtype=float)
    m = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    return m, m - 1.96 * se, m + 1.96 * se


def arl_distribution(chart, limit, loadings, latent_cov, noise_scale, cfg,
                      epsilon, grad_fn, in_control, seed_base, n_trials=N_TRIALS):
    return [
        run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                       epsilon, grad_fn, in_control, seed=seed_base + t)
        for t in range(n_trials)
    ]


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else None
    out = {}
    timing = {}

    for bench_name, cfg in BENCHMARKS.items():
        if only_bench and bench_name != only_bench:
            continue
        loadings, latent_cov, noise_scale = make_process(
            n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1
        )
        n_features = cfg["n_features"]

        x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=11)
        x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                           shift_mag=cfg["shift_mag"], seed=12)
        x_clf_train = np.vstack([x_ref_ic, x_ref_ooc])
        y_clf_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])

        # --- Ablation: PCA-reduced chart (q=8 or q=5) vs. full-dimensional chart (q=p) ---
        q_reduced = min(8, n_features) if bench_name == "SECOM-scale" else min(5, n_features)
        charts_ablation = {
            "reduced_pca": PCA_T2_Chart(n_components=q_reduced).fit(x_ref_ic),
            "full_dim": PCA_T2_Chart(n_components=n_features).fit(x_ref_ic),
        }
        limits_ablation = {k: c.calibrate_limit(x_ref_ic) for k, c in charts_ablation.items()}

        # --- Classifiers: standard, FGSM-adversarial, PGD-adversarial (Madry et al. 2018) ---
        classifiers = {}
        train_times = {}
        for method_name, kwargs in [
            ("standard", dict(adversarial=False)),
            ("fgsm", dict(adversarial=True, method="fgsm", epsilon=0.3)),
            ("pgd", dict(adversarial=True, method="pgd", epsilon=0.3, pgd_steps=7)),
        ]:
            clf = RobustLogisticClassifier(n_features, seed=2)
            t0 = time.perf_counter()
            clf.fit(x_clf_train, y_clf_train, epochs=300, **kwargs)
            train_times[method_name] = time.perf_counter() - t0
            classifiers[method_name] = clf

        # Per-sample inference time (mean over 5000 calls)
        x_probe = sample_in_control(5000, loadings, latent_cov, noise_scale, seed=777)
        inference_times = {}
        for method_name, clf in classifiers.items():
            t0 = time.perf_counter()
            clf.predict_proba(x_probe)
            inference_times[method_name] = (time.perf_counter() - t0) / len(x_probe)

        timing[bench_name] = {"train_seconds": train_times,
                               "inference_seconds_per_sample": inference_times}

        # --- Ablation grid: {reduced_pca, full_dim} x {standard, fgsm, pgd} at eps=0.30 ---
        ablation_grid = {}
        eps_ablation = 0.30
        for chart_name, chart in charts_ablation.items():
            limit = limits_ablation[chart_name]
            ablation_grid[chart_name] = {}
            for method_name, clf in classifiers.items():
                grad_fn = build_classifier_grad_fn(clf)
                dist = arl_distribution(chart, limit, loadings, latent_cov, noise_scale,
                                         cfg, eps_ablation, grad_fn, in_control=True,
                                         seed_base=5000)
                m, lo, hi = ci95(dist)
                ablation_grid[chart_name][method_name] = {
                    "arl0_mean": m, "arl0_ci95_lo": lo, "arl0_ci95_hi": hi
                }

        # --- Full ARL0 sweep with CIs and Welch t-test, standard vs. FGSM vs. PGD, reduced-PCA chart ---
        chart = charts_ablation["reduced_pca"]
        limit = limits_ablation["reduced_pca"]
        sweep = {}
        for eps in EPSILONS:
            sweep[f"eps={eps}"] = {}
            dists = {}
            for method_name, clf in classifiers.items():
                grad_fn = build_classifier_grad_fn(clf)
                dist = arl_distribution(chart, limit, loadings, latent_cov, noise_scale,
                                         cfg, eps, grad_fn, in_control=True, seed_base=9000)
                dists[method_name] = dist
                m, lo, hi = ci95(dist)
                sweep[f"eps={eps}"][method_name] = {
                    "arl0_mean": m, "arl0_ci95_lo": lo, "arl0_ci95_hi": hi
                }
            t_stat, p_val = stats.ttest_ind(dists["standard"], dists["fgsm"], equal_var=False)
            sweep[f"eps={eps}"]["welch_t_standard_vs_fgsm"] = {"t": float(t_stat), "p": float(p_val)}
            t_stat2, p_val2 = stats.ttest_ind(dists["standard"], dists["pgd"], equal_var=False)
            sweep[f"eps={eps}"]["welch_t_standard_vs_pgd"] = {"t": float(t_stat2), "p": float(p_val2)}

        out[bench_name] = {"ablation_grid": ablation_grid, "arl0_sweep_with_ci": sweep}
        print(f"Finished {bench_name}")

    suffix = f"_{only_bench}" if only_bench else ""
    with open(RESULTS_DIR / f"ablation_results{suffix}.json", "w") as f:
        json.dump({"results": out, "timing": timing}, f, indent=2)
    print(f"Saved ablation_results{suffix}.json")


if __name__ == "__main__":
    main()
