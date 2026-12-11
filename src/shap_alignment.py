"""Link between SHAP attribution and the alignment energy A(q).

For a linear classifier SHAP is exact, phi_i(x) = w_i (x_i - mu_i), so an attack delta adds
w_i delta_i to channel i's attribution. Three attack directions (classifier-derived, chart-optimal,
random) are applied to the same 200 in-control samples and masks (TEP-scale, FGSM-trained
classifier, q = k) and compared with 200 faults: SHAP concentration, AUC, relation to the realized
alignment energy, and the mean shift of the classifier logit.

Inputs:  none.
Outputs: results/shap_alignment.json.
Paper:   Section 4.9, "Link to the alignment energy".
"""
import json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from chart_optimal_attack import chart_optimal_direction
from paths import RESULTS_DIR

N, EPS, PI = 200, 0.30, 0.5
p, k = 52, 5
L, Lc, ns = make_process(n_features=p, n_latent=k, rho=0.65, seed=1)
x_ic = sample_in_control(3000, L, Lc, ns, seed=11)
x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=1.5, seed=12)
clf = RobustLogisticClassifier(p, seed=2).fit(np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)],
                                              epochs=300, adversarial=True, method="fgsm", epsilon=EPS)
w = clf.w; mu = x_ic.mean(0)
chart = PCA_T2_Chart(k).fit(x_ic); U, S = chart.pca.components_.T, chart.score_cov_inv
dirs = {"classifier": np.sign(w), "chart_optimal": chart_optimal_direction(U, S),
        "random": np.sign(np.random.default_rng(3).standard_normal(p))}


def conc(phi):
    a = np.sort(np.abs(phi))[::-1]
    return a[:5].sum() / (a.sum() + 1e-12)


faults = sample_out_of_control(N, L, Lc, ns, shift_mag=1.5, seed=5000)
fault_c = np.array([conc(w * (x - mu)) for x in faults])
clean = sample_in_control(N, L, Lc, ns, seed=6000)
masks = np.random.default_rng(7000).random((N, p)) < PI
out = {"n": N, "fault_conc_mean": float(fault_c.mean()), "directions": {}}
for name, v in dirs.items():
    delta = EPS * v * masks
    adv_c = np.array([conc(w * (x + d - mu)) for x, d in zip(clean, delta)])
    D = delta @ U
    E = np.einsum("ij,jk,ik->i", D, S, D)                     # realized alignment energy per sample
    A = float((U.T @ v) @ S @ (U.T @ v))
    logit_push = EPS * float(np.mean(masks @ (w * v)))        # mean shift of the classifier logit
    auc = roc_auc_score(np.r_[np.ones(N), np.zeros(N)], np.r_[fault_c, adv_c])
    r, pr = stats.spearmanr(E, adv_c)
    out["directions"][name] = {"A": A, "E_mean": float(E.mean()), "adv_conc_mean": float(adv_c.mean()),
                               "auc": float(auc), "spearman_E_conc": float(r), "p_E_conc": float(pr),
                               "logit_push": logit_push}
    print(f"{name:14s} A={A:7.3f}  E={E.mean():6.3f}  conc={adv_c.mean():.3f}  AUC={auc:.3f}  "
          f"rho(E,conc)={r:+.2f} (p={pr:.3f})  logit push={logit_push:+.3f}")
print(f"faults: conc={fault_c.mean():.3f}")
json.dump(out, open(RESULTS_DIR / "shap_alignment.json", "w"), indent=2)
