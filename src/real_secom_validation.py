"""Real-data validation on the UCI SECOM data (McCann and Johnston, 2008).

Cleaning: drop channels with more than 50% missing values, median-impute the rest, drop
zero-variance channels. Phase I uses 70% of the pass rows, Phase II bootstraps from the remaining
30%. The reduced chart keeps the smallest q explaining 90% of the standardized Phase I variance.
ARL0 is estimated by bootstrap with common random numbers (identical rows and masks for every chart
and eps). Classifiers are trained on the real pass/fail labels.

Inputs:  data/secom_real.csv.
Outputs: results/secom_real_results.json.
Paper:   Section 4.8; Supplementary Section S7 and Fig. S3; input to distribution_arl0.py.
"""

import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy import stats

from robust_classifier import RobustLogisticClassifier
from paths import DATA_DIR, RESULTS_DIR

RNG_SEED = 0
N_TRIALS = 100
RUN_CAP = 3000
ALPHA = 0.0027
EPSILONS = [0.0, 0.30, 0.50]
SEED_BASE = 1000  # shared by real_secom_validation.py and real_secom_shrinkage.py


def load_secom():
    df = pd.read_csv(DATA_DIR / "secom_real.csv")
    y = df["Pass/Fail"].values
    x = df.drop(columns=["Time", "Pass/Fail"])
    # Drop columns with >50% missing, then median-impute the remainder
    frac_missing = x.isna().mean()
    x = x.loc[:, frac_missing <= 0.5]
    x = x.fillna(x.median())
    # Drop zero-variance columns (uninformative, also break standardization)
    stds = x.std()
    x = x.loc[:, stds > 1e-8]
    return x.values, y


def standardize(x, ref_mean, ref_std):
    return (x - ref_mean) / ref_std


def main():
    x_raw, y = load_secom()
    n, p = x_raw.shape
    print(f"SECOM after cleaning: n={n}, p={p}")

    rng = np.random.default_rng(RNG_SEED)
    pass_idx = np.where(y == -1)[0]
    fail_idx = np.where(y == 1)[0]
    rng.shuffle(pass_idx)

    # Phase I calibration pool (70% of pass rows) vs Phase II bootstrap pool (30%)
    n_phase1 = int(0.7 * len(pass_idx))
    phase1_idx = pass_idx[:n_phase1]
    phase2_idx = pass_idx[n_phase1:]

    ref_mean = x_raw[phase1_idx].mean(axis=0)
    ref_std = x_raw[phase1_idx].std(axis=0)
    ref_std[ref_std < 1e-8] = 1.0

    x_phase1 = standardize(x_raw[phase1_idx], ref_mean, ref_std)
    x_phase2 = standardize(x_raw[phase2_idx], ref_mean, ref_std)
    x_fail = standardize(x_raw[fail_idx], ref_mean, ref_std)

    # Data-driven q: number of components for 90% variance explained (no oracle knowledge used)
    pca_full = PCA(n_components=min(len(phase1_idx) - 1, p), svd_solver="full").fit(x_phase1)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    q_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    q_full = pca_full.n_components_
    print(f"q_90 (90% variance) = {q_90}, q_full (all components) = {q_full}")

    results = {"n": int(n), "p": int(p), "q_90": q_90, "q_full": q_full,
               "n_phase1": len(phase1_idx), "n_phase2": len(phase2_idx),
               "n_fail": len(fail_idx)}

    # --- Fit both chart configurations ---
    def fit_chart(q):
        pca = PCA(n_components=q, svd_solver="full").fit(x_phase1)
        scores = pca.transform(x_phase1)
        mean = scores.mean(axis=0)
        cov_inv = np.linalg.pinv(np.cov(scores, rowvar=False) + 1e-6 * np.eye(q))
        t2_ref = np.einsum('ij,jk,ik->i', scores - mean, cov_inv, scores - mean)
        limit = np.quantile(t2_ref, 1 - ALPHA)
        return pca, mean, cov_inv, limit

    def t2_stat(pca, mean, cov_inv, x):
        scores = pca.transform(x)
        c = scores - mean
        return np.einsum('ij,jk,ik->i', c, cov_inv, c)

    charts = {"reduced_pca": fit_chart(q_90), "full_dim": fit_chart(q_full)}

    # Out-of-sample calibration check: fraction of held-out clean Phase II rows
    # above each chart's limit. A well-calibrated chart gives ~ALPHA (0.0027).
    calib = {}
    for name, (pca_c, mean_c, cov_inv_c, limit_c) in charts.items():
        rate = float(np.mean(t2_stat(pca_c, mean_c, cov_inv_c, x_phase2) > limit_c))
        calib[name] = {"clean_phase2_exceedance_rate": rate, "implied_clean_arl0": (1 / rate) if rate > 0 else None}
        print(f"{name}: clean Phase II exceedance rate = {rate:.4f} (nominal {ALPHA})")
    results["calibration_check"] = calib

    # --- Train classifiers on real pass/fail labels ---
    x_clf_train = np.vstack([x_phase1, x_fail])
    y_clf_train = np.concatenate([np.zeros(len(x_phase1)), np.ones(len(x_fail))])
    clf_std = RobustLogisticClassifier(p, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
    clf_fgsm = RobustLogisticClassifier(p, seed=2).fit(x_clf_train, y_clf_train, epochs=300,
                                                        adversarial=True, method="fgsm", epsilon=0.3)
    classifiers = {"standard": clf_std, "fgsm": clf_fgsm}

    def grad_fn_for(clf):
        def g(x):
            return clf.input_gradient(x)
        return g

    def bootstrap_run_length(pca, mean, cov_inv, limit, epsilon, grad_fn, seed):
        r = np.random.default_rng(seed)
        for t in range(1, RUN_CAP + 1):
            row = x_phase2[r.integers(0, len(x_phase2))].reshape(1, -1)
            # Draw the mask unconditionally (common random numbers): every epsilon,
            # including epsilon=0, sees the identical sequence of bootstrap rows,
            # so differences across epsilon reflect the attack, not resampling.
            mask = r.random(row.shape) < 0.5
            if epsilon > 0:
                g = grad_fn(row)
                row = row + epsilon * np.sign(g) * mask
            stat = t2_stat(pca, mean, cov_inv, row)[0]
            if stat > limit:
                return t
        return RUN_CAP

    ablation_grid = {}
    for chart_name, (pca, mean, cov_inv, limit) in charts.items():
        ablation_grid[chart_name] = {}
        for clf_name, clf in classifiers.items():
            grad_fn = grad_fn_for(clf)
            dist = [bootstrap_run_length(pca, mean, cov_inv, limit, 0.30, grad_fn,
                                          seed=SEED_BASE + trial * 100000)
                    for trial in range(N_TRIALS)]
            m = float(np.mean(dist))
            se = float(np.std(dist, ddof=1) / np.sqrt(len(dist)))
            ablation_grid[chart_name][clf_name] = {
                "arl0_mean": m, "arl0_ci95_lo": m - 1.96 * se, "arl0_ci95_hi": m + 1.96 * se
            }
        # Clean (eps=0) reference for this chart, same bootstrap rows (common random numbers),
        # so attack-induced change can be separated from out-of-sample miscalibration.
        dist0 = [bootstrap_run_length(pca, mean, cov_inv, limit, 0.0, grad_fn_for(clf_std),
                                       seed=SEED_BASE + trial * 100000)
                 for trial in range(N_TRIALS)]
        m0 = float(np.mean(dist0)); se0 = float(np.std(dist0, ddof=1) / np.sqrt(len(dist0)))
        ablation_grid[chart_name]["clean"] = {"arl0_mean": m0, "arl0_ci95_lo": m0 - 1.96 * se0,
                                              "arl0_ci95_hi": m0 + 1.96 * se0}
        print(f"Finished ablation cell: {chart_name} (clean ARL0={m0:.2f})")

    # Welch t-test, standard vs fgsm, on the reduced_pca chart, at eps=0.30
    pca, mean, cov_inv, limit = charts["reduced_pca"]
    sweep = {}
    for eps in EPSILONS:
        d_std = [bootstrap_run_length(pca, mean, cov_inv, limit, eps, grad_fn_for(clf_std), seed=SEED_BASE + t * 100000)
                  for t in range(N_TRIALS)]
        d_fgsm = [bootstrap_run_length(pca, mean, cov_inv, limit, eps, grad_fn_for(clf_fgsm), seed=SEED_BASE + t * 100000)
                   for t in range(N_TRIALS)]
        t_stat, p_val = stats.ttest_ind(d_std, d_fgsm, equal_var=False)
        m_std, se_std = np.mean(d_std), np.std(d_std, ddof=1) / np.sqrt(N_TRIALS)
        m_fgsm, se_fgsm = np.mean(d_fgsm), np.std(d_fgsm, ddof=1) / np.sqrt(N_TRIALS)
        sweep[f"eps={eps}"] = {
            "standard": {"arl0_mean": float(m_std), "arl0_ci95_lo": float(m_std - 1.96 * se_std),
                         "arl0_ci95_hi": float(m_std + 1.96 * se_std)},
            "fgsm": {"arl0_mean": float(m_fgsm), "arl0_ci95_lo": float(m_fgsm - 1.96 * se_fgsm),
                     "arl0_ci95_hi": float(m_fgsm + 1.96 * se_fgsm)},
            "welch_t": {"t": float(t_stat), "p": float(p_val)},
        }
        print(f"Finished sweep eps={eps}")

    results["ablation_grid"] = ablation_grid
    results["arl0_sweep_with_ci"] = sweep

    with open(RESULTS_DIR / "secom_real_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved secom_real_results.json")


if __name__ == "__main__":
    main()
