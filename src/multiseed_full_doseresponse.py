"""Multi-realization q-sweep: attacked ARL0, ARL1 and Lambda(0.30, q).

Six q values, 4 independent process realizations x 25 trials, standard classifier, eps = 0.30.
ARL1 is computed on the out-of-control path under the same attack.

Inputs:  none.
Outputs: results/multiseed_full_doseresponse.json (or ..._<bench>.json).
Paper:   Sections 4.2 and 4.4, Figs. 3 and 4; input to distribution_arl0.py (Table 4).
Usage:   python multiseed_full_doseresponse.py [SECOM-scale|TEP-scale]
"""

import json
import numpy as np
from scipy.stats import spearmanr

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from paths import RESULTS_DIR

N_SEEDS = 4
N_TRIALS_PER_SEED = 25
EPS_FIXED = 0.30
Q_GRIDS = {
    "SECOM-scale": [4, 8, 16, 25, 50, 100],
    "TEP-scale": [2, 5, 10, 13, 26, 52],
}


def grad_fn_for(clf):
    def g(x):
        return clf.input_gradient(x)
    return g


def compute_lambda(U_q, Sigma_s_inv, v, epsilon):
    Uv = U_q.T @ v
    A_q = float(Uv @ Sigma_s_inv @ Uv)
    B_q = float(np.trace(Sigma_s_inv))
    return (epsilon ** 2 / 4.0) * (A_q + B_q)


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}

    for bench_name, cfg in BENCHMARKS.items():
        if only_bench and bench_name != only_bench:
            continue
        q_values = Q_GRIDS[bench_name]
        arl0_by_q = {q: [] for q in q_values}
        arl1_by_q = {q: [] for q in q_values}
        lambda_by_q_seed = {q: [] for q in q_values}

        for l_seed in range(N_SEEDS):
            loadings, latent_cov, noise_scale = make_process(
                n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=l_seed
            )
            n_features = cfg["n_features"]
            x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=100 + l_seed)
            x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                               shift_mag=cfg["shift_mag"], seed=200 + l_seed)
            x_clf_train = np.vstack([x_ref_ic, x_ref_ooc])
            y_clf_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])
            clf = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
            v = np.sign(clf.w)
            grad_fn = grad_fn_for(clf)

            for q in q_values:
                chart = PCA_T2_Chart(n_components=q).fit(x_ref_ic)
                limit = chart.calibrate_limit(x_ref_ic)
                U_q = chart.pca.components_.T
                Sigma_s_inv = chart.score_cov_inv

                lam = compute_lambda(U_q, Sigma_s_inv, v, EPS_FIXED)
                lambda_by_q_seed[q].append(lam)

                rl0 = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                      EPS_FIXED, grad_fn, True, seed=300 + l_seed * 100000 + t * 1000)
                       for t in range(N_TRIALS_PER_SEED)]
                arl0_by_q[q].extend(rl0)

                rl1 = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                      EPS_FIXED, grad_fn, False, seed=400 + l_seed * 100000 + t * 1000)
                       for t in range(N_TRIALS_PER_SEED)]
                arl1_by_q[q].extend(rl1)

            print(f"{bench_name} seed {l_seed} done")

        arl0_means = {q: float(np.mean(arl0_by_q[q])) for q in q_values}
        arl1_means = {q: float(np.mean(arl1_by_q[q])) for q in q_values}
        lambda_means = {q: float(np.mean(lambda_by_q_seed[q])) for q in q_values}

        arl0_list = [arl0_means[q] for q in q_values]
        lambda_list = [lambda_means[q] for q in q_values]

        rho_arl0, p_arl0 = spearmanr(lambda_list, arl0_list)

        print(f"\n=== {bench_name} (n={N_SEEDS} seeds x {N_TRIALS_PER_SEED} trials = {N_SEEDS*N_TRIALS_PER_SEED} per q) ===")
        for q in q_values:
            print(f"  q={q:3d}  ARL0={arl0_means[q]:7.1f}  ARL1={arl1_means[q]:6.2f}  Lambda={lambda_means[q]:8.3f}")
        print(f"  Multi-seed Spearman rho(Lambda, ARL0) = {rho_arl0:.3f} (p={p_arl0:.4f})")

        results[bench_name] = {
            "q_values": q_values,
            "n_seeds": N_SEEDS,
            "n_trials_per_seed": N_TRIALS_PER_SEED,
            "arl0_means": arl0_means,
            "arl1_means": arl1_means,
            "lambda_means": lambda_means,
            "spearman_rho_arl0": float(rho_arl0),
            "spearman_p_arl0": float(p_arl0),
        }

    suffix = f"_{only_bench}" if only_bench else ""
    with open(RESULTS_DIR / f"multiseed_full_doseresponse{suffix}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved multiseed_full_doseresponse{suffix}.json")


if __name__ == "__main__":
    main()
