"""SHAP attribution of faults versus attacks.

For 40 independently sampled pairs (TEP-scale, FGSM-trained classifier), compares the top-5 SHAP
concentration of a genuine fault with that of an attacked in-control sample; reports means with
95% CIs and a paired t-test, and stores one representative pair (the AUC is computed in
plot_shap_distribution.py).

Inputs:  none.
Outputs: results/shap_stats_results.json.
Paper:   Section 4.9 and Fig. 7.
"""

import numpy as np
import shap
from scipy import stats

from data_gen import make_process, sample_in_control, sample_out_of_control, inject_adversarial
from robust_classifier import RobustLogisticClassifier

np.random.seed(0)
N_PAIRS = 40

n_features, n_latent = 52, 5
loadings, latent_cov, noise_scale = make_process(n_features=n_features, n_latent=n_latent, rho=0.65, seed=1)

x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=11)
x_ref_ooc = sample_out_of_control(3000, loadings, latent_cov, noise_scale, shift_mag=1.5, seed=12)
x_train = np.vstack([x_ref_ic, x_ref_ooc])
y_train = np.concatenate([np.zeros(len(x_ref_ic)), np.ones(len(x_ref_ooc))])

clf = RobustLogisticClassifier(n_features, seed=2).fit(x_train, y_train, epochs=300,
                                                        adversarial=True, method="fgsm", epsilon=0.3)


def grad_fn(x):
    return clf.input_gradient(x)


background = x_ref_ic[np.random.choice(len(x_ref_ic), 200, replace=False)]
explainer = shap.LinearExplainer((clf.w, clf.b), background, feature_names=[f"S{i}" for i in range(n_features)])


def top5_concentration(v):
    a = np.abs(v)
    order = np.argsort(a)[::-1]
    return a[order[:5]].sum() / (a.sum() + 1e-12)


fault_concs, adv_concs = [], []
for i in range(N_PAIRS):
    x_fault = sample_out_of_control(1, loadings, latent_cov, noise_scale, shift_mag=1.5, seed=5000 + i)
    x_clean_ic = sample_in_control(1, loadings, latent_cov, noise_scale, seed=6000 + i)
    x_adv = inject_adversarial(x_clean_ic, epsilon=0.3, grad_fn=grad_fn, targeted_frac=0.5, seed=7000 + i)

    shap_fault = explainer.shap_values(x_fault)[0]
    shap_adv = explainer.shap_values(x_adv)[0]
    fault_concs.append(top5_concentration(shap_fault))
    adv_concs.append(top5_concentration(shap_adv))

fault_concs = np.array(fault_concs)
adv_concs = np.array(adv_concs)

m_fault, se_fault = fault_concs.mean(), fault_concs.std(ddof=1) / np.sqrt(N_PAIRS)
m_adv, se_adv = adv_concs.mean(), adv_concs.std(ddof=1) / np.sqrt(N_PAIRS)
t_stat, p_val = stats.ttest_rel(fault_concs, adv_concs)  # paired: same pair index, independent draws though

print(f"Fault top-5 concentration:      mean={m_fault:.4f}  95% CI=({m_fault-1.96*se_fault:.4f}, {m_fault+1.96*se_fault:.4f})")
print(f"Adversarial top-5 concentration: mean={m_adv:.4f}  95% CI=({m_adv-1.96*se_adv:.4f}, {m_adv+1.96*se_adv:.4f})")
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.5f}")

import json
from paths import RESULTS_DIR
with open(RESULTS_DIR / "shap_stats_results.json", "w") as f:
    json.dump({
        "n_pairs": N_PAIRS,
        "fault_mean": float(m_fault), "fault_ci95_lo": float(m_fault - 1.96*se_fault), "fault_ci95_hi": float(m_fault + 1.96*se_fault),
        "adv_mean": float(m_adv), "adv_ci95_lo": float(m_adv - 1.96*se_adv), "adv_ci95_hi": float(m_adv + 1.96*se_adv),
        "paired_t": float(t_stat), "paired_p": float(p_val),
        "fault_concs": fault_concs.tolist(), "adv_concs": adv_concs.tolist(),
    }, f, indent=2)
print("Saved shap_stats_results.json")

# Also save one representative pair's raw SHAP vectors for the concentration-curve figure
x_fault_ex = sample_out_of_control(1, loadings, latent_cov, noise_scale, shift_mag=1.5, seed=5000)
x_clean_ex = sample_in_control(1, loadings, latent_cov, noise_scale, seed=6000)
x_adv_ex = inject_adversarial(x_clean_ex, epsilon=0.3, grad_fn=grad_fn, targeted_frac=0.5, seed=7000)
np.save("shap_fault.npy", explainer.shap_values(x_fault_ex)[0])
np.save("shap_adv.npy", explainer.shap_values(x_adv_ex)[0])
