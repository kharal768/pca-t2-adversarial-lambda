"""Effect of classifier training versus chart dimension on the attack's alignment with the chart.

For 8 process realizations per benchmark, trains standard, FGSM- and PGD-classifiers and computes
the alignment energy A(q) and Lambda(0.30, q) for the reduced (q = k) and full (q = p) charts.

Inputs:  none.
Outputs: results/alignment_by_training.json.
Paper:   Section 5, "Why dimension reduction dominates".
"""
import json
import numpy as np

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import BENCHMARKS
from paths import RESULTS_DIR

EPS, PI = 0.30, 0.5
REGIMES = [("standard", dict(adversarial=False)),
           ("fgsm", dict(adversarial=True, method="fgsm", epsilon=0.3)),
           ("pgd", dict(adversarial=True, method="pgd", epsilon=0.3, pgd_steps=7))]


def lam(chart, v):
    U = chart.pca.components_.T
    S_inv = chart.score_cov_inv
    a = U.T @ v
    A = float(a @ S_inv @ a)
    B = float(np.trace(S_inv))
    return A, EPS ** 2 * (PI ** 2 * A + PI * (1 - PI) * B)


out = {}
for bench, cfg in BENCHMARKS.items():
    k, p = cfg["n_latent"], cfg["n_features"]
    rows = []
    for seed in range(8):
        L, Lc, ns = make_process(n_features=p, n_latent=k, rho=cfg["rho"], seed=seed)
        x_ic = sample_in_control(3000, L, Lc, ns, seed=100 + seed)
        x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=200 + seed)
        X = np.vstack([x_ic, x_oc]); Y = np.r_[np.zeros(3000), np.ones(3000)]
        charts = {"q=k": PCA_T2_Chart(n_components=k).fit(x_ic), "q=p": PCA_T2_Chart(n_components=p).fit(x_ic)}
        vs = {}
        for name, kw in REGIMES:
            clf = RobustLogisticClassifier(p, seed=2).fit(X, Y, epochs=300, **kw)
            vs[name] = np.sign(clf.w)
        r = {"seed": seed}
        for cname, ch in charts.items():
            for name in vs:
                A, Lm = lam(ch, vs[name])
                r[f"A_{cname}_{name}"] = A; r[f"Lambda_{cname}_{name}"] = Lm
        r["sign_agreement_std_fgsm"] = float(np.mean(vs["standard"] == vs["fgsm"]))
        r["sign_agreement_std_pgd"] = float(np.mean(vs["standard"] == vs["pgd"]))
        rows.append(r)

    def med(key):
        return float(np.median([r[key] for r in rows]))

    summ = {}
    for reg in ["fgsm", "pgd"]:
        ratios = [r[f"Lambda_q=k_{reg}"] / r["Lambda_q=k_standard"] for r in rows]
        summ[f"Lambda_ratio_{reg}_vs_std_q=k"] = dict(median=float(np.median(ratios)), min=float(min(ratios)), max=float(max(ratios)))
    qratio = [r["Lambda_q=p_standard"] / r["Lambda_q=k_standard"] for r in rows]
    summ["Lambda_ratio_qp_vs_qk_std"] = dict(median=float(np.median(qratio)), min=float(min(qratio)), max=float(max(qratio)))
    summ["sign_agreement_std_fgsm_median"] = med("sign_agreement_std_fgsm")
    summ["sign_agreement_std_pgd_median"] = med("sign_agreement_std_pgd")
    out[bench] = dict(summary=summ, rows=rows)
    print(bench, json.dumps(summ, indent=1))
json.dump(out, open(RESULTS_DIR / "alignment_by_training.json", "w"), indent=1)
