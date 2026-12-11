"""Distribution-based ARL0 under the masked sign attack, compared with Lambda and simulation.

Under a Gaussian approximation the attacked score is y = s + Delta with
E[Delta] = eps pi U_q' v and Cov(Delta) = eps^2 pi (1 - pi) U_q' U_q, so T2 = y' S^-1 y is a
generalized non-central chi-square, sum_j lambda_j (z_j + b_j)^2. Its exceedance probability above
the control limit h is computed with Imhof's (1961) method, and ARL0 = 1 / P(T2 > h).

Inputs:  results/multiseed_full_doseresponse.json, results/ablation_results.json,
         results/secom_real_results.json, results/secom_real_shrinkage_results.json, data/secom_real.csv.
Outputs: results/distribution_arl0.json.
Paper:   Section 2.6 (Eq. 4), Section 4.3 and Table 4, Section 4.8; Supplementary Section S6.
"""
import json
import time
import numpy as np
from scipy import integrate, stats

from data_gen import make_process, sample_in_control, sample_out_of_control
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from arl_simulation import BENCHMARKS
from paths import RESULTS_DIR

PI = 0.5


def imhof_sf(h, lam, b):
    """P( sum_j lam_j (z_j + b_j)^2 > h ), z_j iid N(0,1)  (Imhof 1961)."""
    lam = np.asarray(lam, float); b2 = np.asarray(b, float) ** 2

    def f(u):
        lu = lam * u
        theta = 0.5 * np.sum(np.arctan(lu) + b2 * lu / (1 + lu ** 2)) - 0.5 * h * u
        rho = np.exp(np.sum(0.25 * np.log1p(lu ** 2) + 0.5 * b2 * lu ** 2 / (1 + lu ** 2)))
        return np.sin(theta) / (u * rho)

    val, _ = integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-12, epsrel=1e-10)
    return float(np.clip(0.5 + val / np.pi, 0.0, 1.0))


def gen_chi2_params(Sigma, S_inv, mu):
    """Write y'S^{-1}y, y ~ N(mu, Sigma), as sum lam_j (z_j + b_j)^2."""
    Lc = np.linalg.cholesky(Sigma + 1e-12 * np.eye(len(Sigma)))
    M = Lc.T @ S_inv @ Lc
    lam, P = np.linalg.eigh((M + M.T) / 2)
    b = P.T @ np.linalg.solve(Lc, mu)
    keep = lam > 1e-12 * lam.max()
    return lam[keep], b[keep]


def predict(U, Sigma_s, S_inv, h, v, eps, pi=PI):
    mu = eps * pi * (U.T @ v)
    Sigma = Sigma_s + (eps ** 2) * pi * (1 - pi) * (U.T @ U)
    lam, b = gen_chi2_params(Sigma, S_inv, mu)
    p = imhof_sf(h, lam, b)
    a = U.T @ v
    Lam = eps ** 2 * (pi ** 2 * float(a @ S_inv @ a) + pi * (1 - pi) * float(np.trace(S_inv @ (U.T @ U))))
    return (1.0 / p if p > 0 else np.inf), Lam, p


def synthetic():
    q_grid = {"SECOM-scale": [4, 8, 16, 25, 50, 100], "TEP-scale": [2, 5, 10, 13, 26, 52]}
    sim = json.load(open(RESULTS_DIR / "multiseed_full_doseresponse.json"))
    out = {}
    for bench, cfg in BENCHMARKS.items():
        pred = {q: [] for q in q_grid[bench]}; lams = {q: [] for q in q_grid[bench]}
        clean = {q: [] for q in q_grid[bench]}; t_dist = 0.0
        for seed in range(4):                      # identical setup to multiseed_full_doseresponse.py
            L, Lc, ns = make_process(n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=seed)
            x_ic = sample_in_control(3000, L, Lc, ns, seed=100 + seed)
            x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=200 + seed)
            clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(
                np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)], epochs=300, adversarial=False)
            v = np.sign(clf.w)
            for q in q_grid[bench]:
                ch = PCA_T2_Chart(n_components=q).fit(x_ic); h = ch.calibrate_limit(x_ic)
                U = ch.pca.components_.T; S_inv = ch.score_cov_inv; Sigma_s = np.linalg.pinv(S_inv)
                t0 = time.perf_counter()
                a0, lam, _ = predict(U, Sigma_s, S_inv, h, v, 0.30)
                t_dist += time.perf_counter() - t0
                c0, _, _ = predict(U, Sigma_s, S_inv, h, v, 0.0)
                pred[q].append(a0); lams[q].append(lam); clean[q].append(c0)
        qs = q_grid[bench]
        s_arl0 = [sim[bench]["arl0_means"][str(q)] for q in qs]
        p_arl0 = [float(np.mean(pred[q])) for q in qs]
        l_mean = [float(np.mean(lams[q])) for q in qs]
        rel = [abs(p - s) / s for p, s in zip(p_arl0, s_arl0)]
        out[bench] = {
            "q_values": qs, "simulated_arl0": s_arl0, "dist_pred_arl0": p_arl0, "lambda": l_mean,
            "dist_pred_clean_arl0": [float(np.mean(clean[q])) for q in qs],
            "spearman_dist_vs_sim": float(stats.spearmanr(p_arl0, s_arl0)[0]),
            "spearman_lambda_vs_sim": float(stats.spearmanr(l_mean, s_arl0)[0]),
            "median_rel_error": float(np.median(rel)), "max_rel_error": float(np.max(rel)),
            "dist_seconds_per_config": t_dist / (4 * len(qs)),
        }
        print(bench, {k: (np.round(v, 3) if isinstance(v, list) else round(v, 4)) for k, v in out[bench].items()})
    return out


def single_seed_eps():
    """Within one fitted chart, how predicted ARL0 and Lambda move with eps (single-seed sweep setup)."""
    sim = json.load(open(RESULTS_DIR / "ablation_results.json"))["results"]
    out = {}
    for bench, cfg in BENCHMARKS.items():
        L, Lc, ns = make_process(n_features=cfg["n_features"], n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1)
        x_ic = sample_in_control(3000, L, Lc, ns, seed=11)
        x_oc = sample_out_of_control(3000, L, Lc, ns, shift_mag=cfg["shift_mag"], seed=12)
        clf = RobustLogisticClassifier(cfg["n_features"], seed=2).fit(
            np.vstack([x_ic, x_oc]), np.r_[np.zeros(3000), np.ones(3000)], epochs=300, adversarial=False)
        v = np.sign(clf.w); q = 8 if bench == "SECOM-scale" else 5
        ch = PCA_T2_Chart(n_components=q).fit(x_ic); h = ch.calibrate_limit(x_ic)
        U = ch.pca.components_.T; S_inv = ch.score_cov_inv; Sigma_s = np.linalg.pinv(S_inv)
        rows = []
        for eps in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]:
            a, lam, _ = predict(U, Sigma_s, S_inv, h, v, eps)
            s = sim[bench]["arl0_sweep_with_ci"].get(f"eps={eps}", {}).get("standard", {}).get("arl0_mean")
            rows.append({"eps": eps, "dist_pred_arl0": a, "lambda": lam, "simulated_arl0": s})
        out[bench] = rows
        print(bench, [(r["eps"], round(r["dist_pred_arl0"], 1), round(r["lambda"], 3), r["simulated_arl0"]) for r in rows])
    return out


def real_secom():
    import real_secom_validation as V
    from sklearn.decomposition import PCA
    from sklearn.covariance import LedoitWolf
    x_raw, y = V.load_secom(); n, p = x_raw.shape
    rng = np.random.default_rng(V.RNG_SEED); pi_idx = np.where(y == -1)[0]; fi = np.where(y == 1)[0]; rng.shuffle(pi_idx)
    n1 = int(0.7 * len(pi_idx)); p1 = pi_idx[:n1]
    m, s = x_raw[p1].mean(0), x_raw[p1].std(0); s[s < 1e-8] = 1
    X1, XF = (x_raw[p1] - m) / s, (x_raw[fi] - m) / s
    clf = RobustLogisticClassifier(p, seed=2).fit(np.vstack([X1, XF]), np.r_[np.zeros(len(X1)), np.ones(len(XF))],
                                                  epochs=300, adversarial=False)
    v = np.sign(clf.input_gradient(X1[:1])).ravel()
    sims = json.load(open(RESULTS_DIR / "secom_real_results.json")); shr = json.load(open(RESULTS_DIR / "secom_real_shrinkage_results.json"))
    out = {}
    for name, q in [("reduced_pca", 125), ("full_dim_ridge", 446)]:
        pca = PCA(n_components=q, svd_solver="full").fit(X1); sc = pca.transform(X1)
        Sigma_s = np.cov(sc, rowvar=False); S_inv = np.linalg.pinv(Sigma_s + 1e-6 * np.eye(q))
        t2 = np.einsum('ij,jk,ik->i', sc - sc.mean(0), S_inv, sc - sc.mean(0)); h = np.quantile(t2, 1 - V.ALPHA)
        U = pca.components_.T
        r = {}
        for eps in [0.0, 0.30]:
            a, lam, pr = predict(U, Sigma_s, S_inv, h, v, eps); r[f"eps={eps}"] = {"dist_pred_arl0": a, "lambda": lam}
        key = "reduced_pca" if name == "reduced_pca" else "full_dim"
        r["simulated_clean"] = sims["ablation_grid"][key]["clean"]["arl0_mean"]
        r["simulated_eps0.3"] = sims["ablation_grid"][key]["standard"]["arl0_mean"]
        r["ucl"] = float(h); r["chi2_q_0.9973"] = float(stats.chi2.ppf(0.9973, q))
        out[name] = r
    lw = LedoitWolf().fit(X1); S_inv = np.linalg.inv(lw.covariance_); Sigma = np.cov(X1, rowvar=False)
    c = X1 - X1.mean(0); h = np.quantile(np.einsum('ij,jk,ik->i', c, S_inv, c), 1 - V.ALPHA)
    r = {}
    for eps in [0.0, 0.30]:
        a, lam, _ = predict(np.eye(p), Sigma, S_inv, h, v, eps); r[f"eps={eps}"] = {"dist_pred_arl0": a, "lambda": lam}
    r["simulated_clean"] = shr["arl0_sweep_with_ci"]["eps=0.0"]["standard"]["arl0_mean"]
    r["simulated_eps0.3"] = shr["arl0_sweep_with_ci"]["eps=0.3"]["standard"]["arl0_mean"]
    r["ucl"] = float(h)
    out["full_dim_ledoit_wolf"] = r
    for k, r in out.items():
        print(k, {kk: (vv if not isinstance(vv, dict) else {a: round(b, 3) for a, b in vv.items()}) for kk, vv in r.items()})
    return out


if __name__ == "__main__":
    res = {"synthetic_multiseed": synthetic(), "single_seed_eps": single_seed_eps(), "real_secom": real_secom()}
    json.dump(res, open(RESULTS_DIR / "distribution_arl0.json", "w"), indent=2, default=float)
    print("Saved distribution_arl0.json")
