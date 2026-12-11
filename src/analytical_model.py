"""Lambda(eps, q) on the single-realization q-sweep, compared with simulated ARL0.

Lambda(eps, q) = (eps^2 / 4) [A(q) + B(q)] for the mask fraction pi = 0.5, with alignment energy
A(q) = (U_q' v)' Sigma_s^-1 (U_q' v) and chart sensitivity B(q) = tr(Sigma_s^-1), computed from the
fitted chart and classifier only. Reports the Spearman correlation with the simulated ARL0.

Inputs:  results/multiseed_doseresponse_results.json.
Outputs: results/analytical_model_validation.json.
Paper:   Supplementary Section S2 and Fig. S2.
"""

import json
import numpy as np
from scipy.stats import spearmanr

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import BENCHMARKS
from paths import RESULTS_DIR


def compute_lambda(bench_name, cfg, q_values, l_seed=0, epsilon=0.30):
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
    v = np.sign(clf.w)  # fixed attack direction for a linear classifier

    results = {}
    for q in q_values:
        chart = PCA_T2_Chart(n_components=q).fit(x_ref_ic)
        U_q = chart.pca.components_.T  # (p, q), orthonormal columns
        Sigma_s_inv = chart.score_cov_inv  # already computed by PCA_T2_Chart.fit

        Uv = U_q.T @ v  # (q,)
        A_q = float(Uv @ Sigma_s_inv @ Uv)
        B_q = float(np.trace(Sigma_s_inv))
        lam = (epsilon ** 2 / 4.0) * (A_q + B_q)
        results[q] = {"A": A_q, "B": B_q, "lambda": lam, "predicted_E_T2": q + lam}
    return results


def main():
    doseresponse = json.load(open(RESULTS_DIR / "multiseed_doseresponse_results.json"))
    validation = {}
    for bench_name, cfg in BENCHMARKS.items():
        dr = doseresponse[bench_name]["q_dose_response"]
        q_values = sorted(int(q) for q in dr.keys())
        analytical = compute_lambda(bench_name, cfg, q_values, l_seed=0, epsilon=0.30)

        empirical_arl0 = [dr[str(q)] for q in q_values]
        predicted_lambda = [analytical[q]["lambda"] for q in q_values]

        # Lambda should correlate NEGATIVELY with ARL0 (bigger predicted shift -> lower ARL0)
        rho, pval = spearmanr(predicted_lambda, empirical_arl0)

        print(f"\n=== {bench_name} ===")
        for q in q_values:
            print(f"  q={q:3d}  Lambda={analytical[q]['lambda']:8.2f}  "
                  f"A={analytical[q]['A']:7.2f}  B={analytical[q]['B']:7.2f}  "
                  f"empirical ARL0={dr[str(q)]:7.1f}")
        print(f"  Spearman rho(Lambda, ARL0) = {rho:.3f} (p={pval:.4f}); expect strongly negative")

        validation[bench_name] = {
            "q_values": q_values,
            "analytical": {str(q): analytical[q] for q in q_values},
            "empirical_arl0": empirical_arl0,
            "spearman_rho": float(rho),
            "spearman_p": float(pval),
        }

    with open(RESULTS_DIR / "analytical_model_validation.json", "w") as f:
        json.dump(validation, f, indent=2)
    print("\nSaved analytical_model_validation.json")


if __name__ == "__main__":
    main()
