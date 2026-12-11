"""Multi-realization ablation at the two chart extremes and the single-realization q-sweep.

(1) Reduced (q = k) versus full-dimensional (q = p) charts, standard versus FGSM classifier, over
    8 independent process realizations x 25 trials (n = 200 per condition), with Welch t-tests.
(2) ARL0 across several q values on one process realization (standard classifier).

Inputs:  none.
Outputs: results/multiseed_doseresponse_results.json (or ..._<bench>.json).
Paper:   Section 4.1 and Fig. 2; Supplementary Section S2 and Fig. S2 (via analytical_model.py).
Usage:   python multiseed_doseresponse.py [SECOM-scale|TEP-scale]
"""

import json
import numpy as np
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import run_arl_trial, BENCHMARKS
from paths import RESULTS_DIR

N_SEEDS = 8
N_TRIALS_PER_SEED = 25   # 8 seeds x 25 trials = 200 total draws per condition
EPS_FIXED = 0.30


def build_classifier_grad_fn(clf):
    def g(x):
        return clf.input_gradient(x)
    return g


def run_condition(bench_name, cfg, q, l_seed):
    loadings, latent_cov, noise_scale = make_process(
        n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=l_seed
    )
    n_features = cfg["n_features"]
    x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=100 + l_seed)
    x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale,
                                       shift_mag=cfg["shift_mag"], seed=200 + l_seed)
    x_clf_train = np.vstack([x_ref_ic, x_ref_ooc])
    y_clf_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])

    chart = PCA_T2_Chart(n_components=q).fit(x_ref_ic)
    limit = chart.calibrate_limit(x_ref_ic)

    clf_std = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
    clf_fgsm = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300,
                                                                  adversarial=True, method="fgsm", epsilon=0.3)
    grad_std = build_classifier_grad_fn(clf_std)
    grad_fgsm = build_classifier_grad_fn(clf_fgsm)

    out = {}
    for name, grad_fn in [("standard", grad_std), ("fgsm", grad_fgsm)]:
        rls = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                              EPS_FIXED, grad_fn, in_control=True, seed=300 + l_seed * 1000 + t)
               for t in range(N_TRIALS_PER_SEED)]
        out[name] = rls
    return out


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}
    for bench_name, cfg in BENCHMARKS.items():
        if only_bench and bench_name != only_bench:
            continue
        k = cfg["n_latent"]
        p = cfg["n_features"]

        # --- (1) Multi-seed ablation at the two extremes ---
        extremes = {}
        for q_label, q in [("reduced_pca_q_eq_k", k), ("full_dim_q_eq_p", p)]:
            all_trials = {"standard": [], "fgsm": []}
            for l_seed in range(N_SEEDS):
                out = run_condition(bench_name, cfg, q, l_seed)
                all_trials["standard"].extend(out["standard"])
                all_trials["fgsm"].extend(out["fgsm"])
            entry = {}
            for name, vals in all_trials.items():
                m = float(np.mean(vals))
                se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                entry[name] = {"mean": m, "ci95_lo": m - 1.96 * se, "ci95_hi": m + 1.96 * se, "n_total": len(vals)}
            t_stat, p_val = stats.ttest_ind(all_trials["standard"], all_trials["fgsm"], equal_var=False)
            entry["welch_t_standard_vs_fgsm"] = {"t": float(t_stat), "p": float(p_val)}
            extremes[q_label] = entry
            print(f"{bench_name} {q_label} (q={q}) done, n_seeds={N_SEEDS}")

        # --- (2) q dose-response (single seed=0, standard classifier only, for tractability) ---
        q_grid = sorted(set([max(2, k // 2), k, k * 2, max(k * 2, p // 4), p // 2, p]))
        q_grid = [q for q in q_grid if q <= p]
        dose_response = {}
        for q in q_grid:
            out = run_condition(bench_name, cfg, q, l_seed=0)
            m_std = float(np.mean(out["standard"]))
            dose_response[str(q)] = m_std
            print(f"{bench_name} dose-response q={q}: ARL0={m_std:.1f}")

        results[bench_name] = {
            "true_k": k, "true_p": p,
            "multi_seed_extremes": extremes,
            "q_dose_response": dose_response,
        }

    suffix = f"_{only_bench}" if only_bench else ""
    with open(RESULTS_DIR / f"multiseed_doseresponse_results{suffix}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved multiseed_doseresponse_results{suffix}.json")


if __name__ == "__main__":
    main()
