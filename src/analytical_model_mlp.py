"""Lambda(eps, q) for the MLP interpretation classifier.

The MLP's attack direction depends on the input, so it is linearized at the in-control operating
point: v0 = sign(gradient of the logit at the Phase I mean), and the closed form is evaluated with v0.
Simulated ARL0 is computed alongside for comparison (TEP-scale, eps = 0.30).

Inputs:  none.
Outputs: results/mlp_analytical_validation.json.
Paper:   Section 4.7 and Fig. 5.
"""

import json
import numpy as np
from scipy.stats import spearmanr

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from mlp_classifier import SmallMLPClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from paths import RESULTS_DIR

Q_VALUES = [2, 5, 10, 13, 26, 52]
EPSILON = 0.30
N_TRIALS = 25


def main():
    cfg = BENCHMARKS["TEP-scale"]
    loadings, latent_cov, noise_scale = make_process(
        n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=0
    )
    n_features = cfg["n_features"]
    x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=100)
    x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                       shift_mag=cfg["shift_mag"], seed=200)
    x_train = np.vstack([x_ref_ic, x_ref_ooc])
    y_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])

    mlp = SmallMLPClassifier(n_features, n_hidden=16, seed=2).fit(x_train, y_train, epochs=300, adversarial=False)

    # Local linearization: attack direction evaluated at the in-control operating point
    x_bar = x_ref_ic.mean(axis=0, keepdims=True)
    grad_at_mean = mlp.input_gradient(x_bar)[0]
    v0 = np.sign(grad_at_mean)

    def grad_fn(x):
        return mlp.input_gradient(x)

    results = {"v0_computed_at": "in-control empirical mean", "q_values": Q_VALUES}
    analytical, empirical = {}, {}

    for q in Q_VALUES:
        chart = PCA_T2_Chart(n_components=q).fit(x_ref_ic)
        U_q = chart.pca.components_.T
        Sigma_s_inv = chart.score_cov_inv
        Uv = U_q.T @ v0
        A_q = float(Uv @ Sigma_s_inv @ Uv)
        B_q = float(np.trace(Sigma_s_inv))
        lam = (EPSILON ** 2 / 4.0) * (A_q + B_q)
        analytical[q] = lam

        limit = chart.calibrate_limit(x_ref_ic)
        rls = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                              EPSILON, grad_fn, True, seed=300 + t * 10000)
               for t in range(N_TRIALS)]
        empirical[q] = float(np.mean(rls))
        print(f"q={q:3d}  Lambda_MLP={lam:8.3f}   empirical ARL0={empirical[q]:7.1f}")

    lam_vals = [analytical[q] for q in Q_VALUES]
    arl_vals = [empirical[q] for q in Q_VALUES]
    rho, pval = spearmanr(lam_vals, arl_vals)
    print(f"\nSpearman rho(Lambda_MLP, ARL0) = {rho:.3f} (p={pval:.4f})")

    results["analytical"] = analytical
    results["empirical_arl0"] = empirical
    results["spearman_rho"] = float(rho)
    results["spearman_p"] = float(pval)

    with open(RESULTS_DIR / "mlp_analytical_validation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved mlp_analytical_validation.json")


if __name__ == "__main__":
    main()
