"""Real SECOM: sensitivity to the q-selection threshold and to the shrinkage intensity.

(a) Reduced PCA chart at 80/85/90/95/99% cumulative explained variance.
(b) Full-dimensional chart with covariance (1 - d) S + d (tr S / p) I for d in {0.1, 0.2, 0.3, LW,
    0.6, 0.8}, where d = LW is the Ledoit-Wolf intensity.
For each chart: held-out clean exceedance rate, clean and attacked (eps = 0.30) ARL0, Lambda(0.30) and the control limit h.

Inputs:  data/secom_real.csv.
Outputs: results/real_secom_sensitivity.json.
Paper:   Section 4.8, "Chart construction", and Table 5.
"""
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf, ShrunkCovariance

import real_secom_validation as V
from robust_classifier import RobustLogisticClassifier
from paths import RESULTS_DIR

EPS, N_TRIALS = 0.30, 100
x_raw, y = V.load_secom(); n, p = x_raw.shape
rng = np.random.default_rng(V.RNG_SEED)
pass_idx, fail_idx = np.where(y == -1)[0], np.where(y == 1)[0]; rng.shuffle(pass_idx)
n1 = int(0.7 * len(pass_idx)); p1, p2 = pass_idx[:n1], pass_idx[n1:]
m, s = x_raw[p1].mean(0), x_raw[p1].std(0); s[s < 1e-8] = 1.0
X1, X2, XF = (x_raw[p1] - m) / s, (x_raw[p2] - m) / s, (x_raw[fail_idx] - m) / s
clf = RobustLogisticClassifier(p, seed=2).fit(np.vstack([X1, XF]), np.r_[np.zeros(len(X1)), np.ones(len(XF))],
                                              epochs=300, adversarial=False)
v = np.sign(clf.input_gradient(X1[:1])).ravel()


def make_chart(transform, center, S_inv):
    def t2(x):
        c = transform(x) - center
        return np.einsum("ij,jk,ik->i", c, S_inv, c)
    lim = float(np.quantile(t2(X1), 1 - V.ALPHA))
    return t2, lim


def run_length(t2, lim, eps, seed):
    r = np.random.default_rng(seed)
    for t in range(1, V.RUN_CAP + 1):
        row = X2[r.integers(0, len(X2))].reshape(1, -1)
        mask = r.random(row.shape) < 0.5                     # drawn unconditionally (CRN)
        if eps > 0:
            row = row + eps * np.sign(clf.input_gradient(row)) * mask
        if t2(row)[0] > lim:
            return t
    return V.RUN_CAP


def evaluate(t2, lim, U, S_inv):
    rate = float(np.mean(t2(X2) > lim))
    arl = {}
    for e in (0.0, EPS):
        rl = np.array([run_length(t2, lim, e, V.SEED_BASE + k * 100000) for k in range(N_TRIALS)], float)
        arl[e] = (float(rl.mean()), float(1.96 * rl.std(ddof=1) / np.sqrt(N_TRIALS)))
    a = U.T @ v
    lam = EPS ** 2 / 4 * (float(a @ S_inv @ a) + float(np.trace(S_inv @ (U.T @ U))))
    return {"heldout_exceedance": rate, "clean_arl0": arl[0.0][0], "clean_ci": arl[0.0][1],
            "attacked_arl0": arl[EPS][0], "attacked_ci": arl[EPS][1],
            "rel_change": arl[EPS][0] / arl[0.0][0] - 1, "lambda": lam, "ucl": lim}


out = {"q_rule": {}, "shrinkage": {}}
pca_all = PCA(n_components=min(len(X1) - 1, p), svd_solver="full").fit(X1)
cum = np.cumsum(pca_all.explained_variance_ratio_)
for thr in (0.80, 0.85, 0.90, 0.95, 0.99):
    q = int(np.searchsorted(cum, thr) + 1)
    pca = PCA(n_components=q, svd_solver="full").fit(X1); sc = pca.transform(X1)
    S_inv = np.linalg.pinv(np.cov(sc, rowvar=False) + 1e-6 * np.eye(q))
    t2, lim = make_chart(pca.transform, sc.mean(0), S_inv)
    res = evaluate(t2, lim, pca.components_.T, S_inv); res["q"] = q
    out["q_rule"][str(thr)] = res
    print(f"var {thr:.2f}: q={q:3d}  exceed={res['heldout_exceedance']:.4f}  clean={res['clean_arl0']:.1f}  "
          f"att={res['attacked_arl0']:.1f}  change={100*res['rel_change']:+.1f}%  Lambda={res['lambda']:.2f}", flush=True)

lw_d = float(LedoitWolf().fit(X1).shrinkage_)
for d in (0.1, 0.2, 0.3, lw_d, 0.6, 0.8):
    cov = ShrunkCovariance(shrinkage=d).fit(X1).covariance_
    S_inv = np.linalg.inv(cov)
    t2, lim = make_chart(lambda x: x, X1.mean(0), S_inv)
    res = evaluate(t2, lim, np.eye(p), S_inv); res["is_ledoit_wolf"] = bool(d == lw_d)
    out["shrinkage"][f"{d:.3f}"] = res
    print(f"shrink {d:.3f}{' (LW)' if d == lw_d else ''}: exceed={res['heldout_exceedance']:.4f}  clean={res['clean_arl0']:.1f}  "
          f"att={res['attacked_arl0']:.1f}  change={100*res['rel_change']:+.1f}%  Lambda={res['lambda']:.2f}", flush=True)
json.dump(out, open(RESULTS_DIR / "real_secom_sensitivity.json", "w"), indent=2)
print("saved")
