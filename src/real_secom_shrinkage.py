"""Real SECOM: full-dimensional chart with Ledoit-Wolf shrinkage covariance.

Compares the reduced PCA chart, a full-dimensional chart with a fixed 1e-6 ridge and a
full-dimensional chart with the Ledoit-Wolf covariance (1 - d) S + d (tr S / p) I, on the same split,
standardization, classifiers and common-random-numbers bootstrap as real_secom_validation.py.

Inputs:  data/secom_real.csv.
Outputs: results/secom_real_shrinkage_results.json.
Paper:   Section 4.8 and Fig. 6; input to distribution_arl0.py.
"""

import json
import numpy as np
from sklearn.covariance import LedoitWolf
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
    import pandas as pd
    df = pd.read_csv(DATA_DIR / "secom_real.csv")
    y = df["Pass/Fail"].values
    x = df.drop(columns=["Time", "Pass/Fail"])
    frac_missing = x.isna().mean()
    x = x.loc[:, frac_missing <= 0.5]
    x = x.fillna(x.median())
    stds = x.std()
    x = x.loc[:, stds > 1e-8]
    return x.values, y


def standardize(x, ref_mean, ref_std):
    return (x - ref_mean) / ref_std


def main():
    x_raw, y = load_secom()
    n, p = x_raw.shape
    rng = np.random.default_rng(RNG_SEED)
    pass_idx = np.where(y == -1)[0]
    fail_idx = np.where(y == 1)[0]
    rng.shuffle(pass_idx)
    n_phase1 = int(0.7 * len(pass_idx))
    phase1_idx = pass_idx[:n_phase1]
    phase2_idx = pass_idx[n_phase1:]

    ref_mean = x_raw[phase1_idx].mean(axis=0)
    ref_std = x_raw[phase1_idx].std(axis=0)
    ref_std[ref_std < 1e-8] = 1.0
    x_phase1 = standardize(x_raw[phase1_idx], ref_mean, ref_std)
    x_phase2 = standardize(x_raw[phase2_idx], ref_mean, ref_std)
    x_fail = standardize(x_raw[fail_idx], ref_mean, ref_std)

    # Fit Ledoit-Wolf shrinkage covariance on the FULL p-dimensional standardized
    # Phase I sample directly (no PCA reduction): the regularized full-dimensional chart.
    lw = LedoitWolf().fit(x_phase1)
    shrinkage = lw.shrinkage_
    cov_shrunk = lw.covariance_
    cov_shrunk_inv = np.linalg.inv(cov_shrunk)
    mean_full = x_phase1.mean(axis=0)

    def t2_full_shrunk(x):
        c = x - mean_full
        return np.einsum('ij,jk,ik->i', c, cov_shrunk_inv, c)

    t2_ref = t2_full_shrunk(x_phase1)
    limit_shrunk = np.quantile(t2_ref, 1 - ALPHA)
    print(f"Ledoit-Wolf shrinkage intensity: {shrinkage:.4f} (0=no shrinkage, 1=full shrinkage to scaled identity)")
    print(f"Shrunk full-dim control limit: {limit_shrunk:.2f}")

    # Sanity check: clean (eps=0) run lengths without any attack
    full_rate = float(np.mean(t2_full_shrunk(x_phase2) > limit_shrunk))
    print(f"Shrunk full-dim: clean Phase II exceedance rate = {full_rate:.4f} (nominal {ALPHA})")
    r = np.random.default_rng(999)
    clean_stats = t2_full_shrunk(x_phase2[r.integers(0, len(x_phase2), size=50)])
    n_exceed = (clean_stats > limit_shrunk).sum()
    print(f"Of 50 clean held-out Phase II draws, {n_exceed} exceed the shrunk limit (should be ~{50*ALPHA:.2f} if well-calibrated)")

    # --- Classifiers (as in real_secom_validation.py) ---
    x_clf_train = np.vstack([x_phase1, x_fail])
    y_clf_train = np.concatenate([np.zeros(len(x_phase1)), np.ones(len(x_fail))])
    clf_std = RobustLogisticClassifier(p, seed=2).fit(x_clf_train, y_clf_train, epochs=300, adversarial=False)
    clf_fgsm = RobustLogisticClassifier(p, seed=2).fit(x_clf_train, y_clf_train, epochs=300,
                                                        adversarial=True, method="fgsm", epsilon=0.3)

    def grad_fn_for(clf):
        def g(x):
            return clf.input_gradient(x)
        return g

    def bootstrap_run_length_shrunk(epsilon, grad_fn, seed):
        rr = np.random.default_rng(seed)
        for t in range(1, RUN_CAP + 1):
            row = x_phase2[rr.integers(0, len(x_phase2))].reshape(1, -1)
            # Draw the mask unconditionally (common random numbers): every epsilon,
            # including epsilon=0, sees the identical sequence of bootstrap rows,
            # so differences across epsilon reflect the attack, not resampling.
            mask = rr.random(row.shape) < 0.5
            if epsilon > 0:
                g = grad_fn(row)
                row = row + epsilon * np.sign(g) * mask
            stat = t2_full_shrunk(row)[0]
            if stat > limit_shrunk:
                return t
        return RUN_CAP

    results = {"shrinkage_intensity": float(shrinkage), "limit_shrunk": float(limit_shrunk),
               "clean_exceedance_check": {"n_draws": 50, "n_exceed": int(n_exceed)},
               "clean_phase2_exceedance_rate": full_rate}
    sweep = {}
    for eps in EPSILONS:
        d_std = [bootstrap_run_length_shrunk(eps, grad_fn_for(clf_std), seed=SEED_BASE + t * 100000)
                 for t in range(N_TRIALS)]
        d_fgsm = [bootstrap_run_length_shrunk(eps, grad_fn_for(clf_fgsm), seed=SEED_BASE + t * 100000)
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
        print(f"eps={eps}: std ARL0={m_std:.2f}, fgsm ARL0={m_fgsm:.2f}, p={p_val:.3f}")

    results["arl0_sweep_with_ci"] = sweep
    with open(RESULTS_DIR / "secom_real_shrinkage_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved secom_real_shrinkage_results.json")


if __name__ == "__main__":
    main()
