"""Chart-optimal attack direction and a single-realization comparison with the classifier-derived attack.

The direction v in {-1, +1}^p that maximizes A(q) = v' M v with M = U_q Sigma_s^-1 U_q' is
approximated by the sign of the leading eigenvector of M. This module provides that direction and
A(q); run as a script it compares both attacks on one process realization (n = 100 per arm).

Inputs:  none.
Outputs: results/chart_optimal_attack.json (or chart_optimal_attack_<bench>.json).
Paper:   Section 4.5 (chart-optimal direction); Supplementary Section S4.
Usage:   python chart_optimal_attack.py [SECOM-scale|TEP-scale]
"""

import json
import numpy as np

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from paths import RESULTS_DIR

EPS_FIXED = 0.30
N_TRIALS = 100


def chart_optimal_direction(U_q, Sigma_s_inv):
    M = U_q @ Sigma_s_inv @ U_q.T  # p x p, PSD, rank <= q
    eigvals, eigvecs = np.linalg.eigh(M)
    leading = eigvecs[:, np.argmax(eigvals)]
    return np.sign(leading)


def compute_A(U_q, Sigma_s_inv, v):
    Uv = U_q.T @ v
    return float(Uv @ Sigma_s_inv @ Uv)


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}

    for bench_name, cfg in BENCHMARKS.items():
        if only_bench and bench_name != only_bench:
            continue
        n_features = cfg["n_features"]
        loadings, latent_cov, noise_scale = make_process(
            n_features=n_features, n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1
        )
        x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=100)
        x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                           shift_mag=cfg["shift_mag"], seed=200)
        x_clf_train = np.vstack([x_ref_ic, x_ref_ooc])
        y_clf_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])
        clf = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
        v_classifier = np.sign(clf.w)

        q_true = cfg["n_latent"]
        chart = PCA_T2_Chart(n_components=q_true).fit(x_ref_ic)
        limit = chart.calibrate_limit(x_ref_ic)
        U_q = chart.pca.components_.T
        Sigma_s_inv = chart.score_cov_inv

        v_chart = chart_optimal_direction(U_q, Sigma_s_inv)

        A_classifier = compute_A(U_q, Sigma_s_inv, v_classifier)
        A_chart = compute_A(U_q, Sigma_s_inv, v_chart)
        cosine_sim = float(np.dot(v_classifier, v_chart) / n_features)

        def grad_fn_classifier(x):
            return clf.input_gradient(x)

        def grad_fn_chart(x):
            # fixed direction attack: gradient-agnostic, always returns v_chart
            return np.tile(v_chart, (x.shape[0], 1))

        arl0_classifier = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                          EPS_FIXED, grad_fn_classifier, True, seed=500 + t * 10000)
                            for t in range(N_TRIALS)]
        arl0_chart = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                     EPS_FIXED, grad_fn_chart, True, seed=500 + t * 10000)
                       for t in range(N_TRIALS)]

        m_clf, m_chart = float(np.mean(arl0_classifier)), float(np.mean(arl0_chart))
        se_clf = float(np.std(arl0_classifier, ddof=1) / np.sqrt(N_TRIALS))
        se_chart = float(np.std(arl0_chart, ddof=1) / np.sqrt(N_TRIALS))

        from scipy import stats
        t_stat, p_val = stats.ttest_ind(arl0_classifier, arl0_chart, equal_var=False)

        print(f"\n=== {bench_name} (q={q_true}) ===")
        print(f"  A(q) classifier-derived attack: {A_classifier:.3f}")
        print(f"  A(q) chart-optimal attack:      {A_chart:.3f}  ({A_chart/max(A_classifier,1e-9):.2f}x classifier's)")
        print(f"  cosine(v_classifier, v_chart) = {cosine_sim:.3f}")
        print(f"  ARL0 under classifier-derived attack: {m_clf:.1f} +/- {1.96*se_clf:.1f}")
        print(f"  ARL0 under chart-optimal attack:      {m_chart:.1f} +/- {1.96*se_chart:.1f}")
        print(f"  Welch t-test: t={t_stat:.3f}, p={p_val:.4f}")

        results[bench_name] = {
            "q": q_true,
            "A_classifier": A_classifier,
            "A_chart_optimal": A_chart,
            "A_ratio": A_chart / max(A_classifier, 1e-9),
            "cosine_similarity": cosine_sim,
            "arl0_classifier_mean": m_clf,
            "arl0_classifier_ci95": [m_clf - 1.96*se_clf, m_clf + 1.96*se_clf],
            "arl0_chart_optimal_mean": m_chart,
            "arl0_chart_optimal_ci95": [m_chart - 1.96*se_chart, m_chart + 1.96*se_chart],
            "welch_t": float(t_stat),
            "welch_p": float(p_val),
        }

    suffix = f"_{only_bench}" if only_bench else ""
    with open(RESULTS_DIR / f"chart_optimal_attack{suffix}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved chart_optimal_attack{suffix}.json")


if __name__ == "__main__":
    main()
