"""Equivalence test (TOST) of standard versus FGSM training on the reduced chart.

Two one-sided tests with a pre-specified bound of Delta = 15 ARL0 units on the highest-power
comparison (8 process realizations, reduced chart, n = 200 per arm, eps = 0.30), with Welch t-tests.

Inputs:  none.
Outputs: results/tost_results.json (or tost_results_<bench>.json).
Paper:   Section 4.6.
Usage:   python tost_test.py [SECOM-scale|TEP-scale]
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
N_TRIALS_PER_SEED = 25
EPS_FIXED = 0.30
DELTA = 15.0  # pre-specified minimum meaningful ARL0 effect (about 5% of the baseline ARL0)


def grad_fn_for(clf):
    def g(x):
        return clf.input_gradient(x)
    return g


def tost(sample1, sample2, delta):
    """Two one-sided t-tests for equivalence of means within +/- delta."""
    diff = np.mean(sample1) - np.mean(sample2)
    n1, n2 = len(sample1), len(sample2)
    se = np.sqrt(np.var(sample1, ddof=1)/n1 + np.var(sample2, ddof=1)/n2)
    # Welch-Satterthwaite df
    v1, v2 = np.var(sample1, ddof=1)/n1, np.var(sample2, ddof=1)/n2
    df = (v1+v2)**2 / (v1**2/(n1-1) + v2**2/(n2-1))
    t_lower = (diff - (-delta)) / se   # test diff > -delta
    t_upper = (diff - delta) / se      # test diff < delta
    p_lower = 1 - stats.t.cdf(t_lower, df)
    p_upper = stats.t.cdf(t_upper, df)
    p_tost = max(p_lower, p_upper)
    equivalent = p_tost < 0.05
    return {"diff": float(diff), "se": float(se), "df": float(df),
            "p_lower": float(p_lower), "p_upper": float(p_upper),
            "p_tost": float(p_tost), "equivalent_at_delta": bool(equivalent)}


def main():
    import sys
    only_bench = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}

    for bench_name, cfg in BENCHMARKS.items():
        if only_bench and bench_name != only_bench:
            continue
        q_true = cfg["n_latent"]
        std_all, fgsm_all = [], []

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

            clf_std = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
            clf_fgsm = RobustLogisticClassifier(n_features, seed=2).fit(x_clf_train, y_clf_train, epochs=300,
                                                                          adversarial=True, method="fgsm", epsilon=0.3)
            chart = PCA_T2_Chart(n_components=q_true).fit(x_ref_ic)
            limit = chart.calibrate_limit(x_ref_ic)

            rl_std = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                     EPS_FIXED, grad_fn_for(clf_std), True, seed=300 + l_seed*100000 + t*1000)
                      for t in range(N_TRIALS_PER_SEED)]
            rl_fgsm = [run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                                      EPS_FIXED, grad_fn_for(clf_fgsm), True, seed=300 + l_seed*100000 + t*1000)
                       for t in range(N_TRIALS_PER_SEED)]
            std_all.extend(rl_std)
            fgsm_all.extend(rl_fgsm)
            print(f"{bench_name} seed {l_seed} done")

        std_all = np.array(std_all)
        fgsm_all = np.array(fgsm_all)

        t_stat, p_welch = stats.ttest_ind(std_all, fgsm_all, equal_var=False)
        tost_result = tost(std_all, fgsm_all, DELTA)

        print(f"\n=== {bench_name}: TOST equivalence test (n={len(std_all)} per arm, Delta={DELTA}) ===")
        print(f"  Welch: t={t_stat:.3f}, p={p_welch:.4f}")
        print(f"  Mean diff (std - fgsm): {tost_result['diff']:.2f}")
        print(f"  TOST p-value: {tost_result['p_tost']:.4f}  ->  {'EQUIVALENT within +/-'+str(DELTA) if tost_result['equivalent_at_delta'] else 'INCONCLUSIVE (neither different nor equivalent)'}")

        results[bench_name] = {
            "n_per_arm": len(std_all), "delta": DELTA,
            "welch_t": float(t_stat), "welch_p": float(p_welch),
            **tost_result,
        }

    suffix = f"_{only_bench}" if only_bench else ""
    with open(RESULTS_DIR / f"tost_results{suffix}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved tost_results{suffix}.json")


if __name__ == "__main__":
    main()
