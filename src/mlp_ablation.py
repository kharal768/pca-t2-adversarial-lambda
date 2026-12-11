"""MLP interpretation classifier: accuracy, FGSM/PGD weight divergence and chart-dimension ablation.

Trains standard, FGSM- and PGD-MLP classifiers and compares attacked ARL0 (eps = 0.30, n = 60 per
cell) for the reduced (q = k) and full-dimensional (q = p) charts.

Inputs:  none.
Outputs: results/mlp_results_<bench>.json.
Paper:   Section 4.7.
Usage:   python mlp_ablation.py [TEP-scale|SECOM-scale]   (default TEP-scale)
"""
import json
import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from mlp_classifier import SmallMLPClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from paths import RESULTS_DIR

N_TRIALS = 60
EPS_FIXED = 0.30


def grad_fn_for(clf):
    def g(x):
        return clf.input_gradient(x)
    return g


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else "TEP-scale"
    cfg = BENCHMARKS[only_bench]
    loadings, latent_cov, noise_scale = make_process(
        n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1
    )
    n_features = cfg["n_features"]
    x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=11)
    x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                       shift_mag=cfg["shift_mag"], seed=12)
    x_train = np.vstack([x_ref_ic, x_ref_ooc])
    y_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])

    x_test_ic = sample_in_control(500, loadings, latent_cov, noise_scale, seed=99)
    x_test_ooc = sample_out_of_control(500, loadings, latent_cov, noise_scale,
                                        shift_mag=cfg["shift_mag"], seed=100)
    x_test = np.vstack([x_test_ic, x_test_ooc])
    y_test = np.concatenate([np.zeros(500), np.ones(500)])

    classifiers = {}
    for name, kwargs in [("standard", dict(adversarial=False)),
                          ("fgsm", dict(adversarial=True, method="fgsm", epsilon=0.3)),
                          ("pgd", dict(adversarial=True, method="pgd", epsilon=0.3, pgd_steps=7))]:
        clf = SmallMLPClassifier(n_features, n_hidden=16, seed=2).fit(x_train, y_train, epochs=300, **kwargs)
        classifiers[name] = clf

    # Check whether FGSM and PGD weights actually diverge (unlike the linear case)
    w_diff_W1 = np.abs(classifiers["fgsm"].W1 - classifiers["pgd"].W1).mean()
    w_diff_W2 = np.abs(classifiers["fgsm"].W2 - classifiers["pgd"].W2).mean()
    acc_std = classifiers["standard"].accuracy(x_test, y_test)
    acc_fgsm = classifiers["fgsm"].accuracy(x_test, y_test)
    acc_pgd = classifiers["pgd"].accuracy(x_test, y_test)

    print(f"[{only_bench}] Mean |W1_fgsm - W1_pgd| = {w_diff_W1:.5f}, |W2_fgsm - W2_pgd| = {w_diff_W2:.5f}")
    print(f"Clean accuracy: std={acc_std:.4f} fgsm={acc_fgsm:.4f} pgd={acc_pgd:.4f}")

    # Ablation: reduced-PCA vs full-dim chart, at eps=0.30, for MLP-std vs MLP-fgsm vs MLP-pgd
    q_reduced = cfg["n_latent"]
    q_full = n_features
    ablation = {}
    for q_label, q in [("reduced_pca", q_reduced), ("full_dim", q_full)]:
        chart = PCA_T2_Chart(n_components=q).fit(x_ref_ic)
        limit = chart.calibrate_limit(x_ref_ic)
        ablation[q_label] = {}
        for clf_name, clf in classifiers.items():
            grad_fn = grad_fn_for(clf)
            dist = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                   EPS_FIXED, grad_fn, in_control=True, seed=400 + t * 10000)
                    for t in range(N_TRIALS)]
            m = float(np.mean(dist))
            se = float(np.std(dist, ddof=1) / np.sqrt(len(dist)))
            ablation[q_label][clf_name] = {"mean": m, "ci95_lo": m - 1.96 * se, "ci95_hi": m + 1.96 * se}
        print(f"{only_bench} {q_label} (q={q}): " +
              ", ".join(f"{k}={v['mean']:.1f}" for k, v in ablation[q_label].items()))

    t_stat, p_val = stats.ttest_ind(
        [run_arl_trial(PCA_T2_Chart(n_components=q_reduced).fit(x_ref_ic),
                        PCA_T2_Chart(n_components=q_reduced).fit(x_ref_ic).calibrate_limit(x_ref_ic),
                        loadings, latent_cov, noise_scale, cfg, EPS_FIXED, grad_fn_for(classifiers["standard"]),
                        True, seed=500 + t * 10000) for t in range(N_TRIALS)],
        [run_arl_trial(PCA_T2_Chart(n_components=q_reduced).fit(x_ref_ic),
                        PCA_T2_Chart(n_components=q_reduced).fit(x_ref_ic).calibrate_limit(x_ref_ic),
                        loadings, latent_cov, noise_scale, cfg, EPS_FIXED, grad_fn_for(classifiers["fgsm"]),
                        True, seed=500 + t * 10000) for t in range(N_TRIALS)],
        equal_var=False)

    results = {
        "weight_divergence": {"W1_mean_abs_diff": float(w_diff_W1), "W2_mean_abs_diff": float(w_diff_W2)},
        "clean_accuracy": {"standard": float(acc_std), "fgsm": float(acc_fgsm), "pgd": float(acc_pgd)},
        "ablation": ablation,
        "welch_t_standard_vs_fgsm_reduced_pca": {"t": float(t_stat), "p": float(p_val)},
    }
    with open(RESULTS_DIR / f"mlp_results_{only_bench}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved mlp_results_{only_bench}.json")


if __name__ == "__main__":
    main()
