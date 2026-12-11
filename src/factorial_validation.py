"""Factorial validation of Lambda(eps, q, pi) and of the distribution-based ARL0.

Forty configurations are sampled from the full grid
    p in {30, 50, 80, 120}, k in {3, 5, 8}, rho in {0.3, 0.55, 0.8}, pi in {0.1, 0.25, 0.5, 0.75},
    in-control distribution in {Gaussian, t5 (heavy-tailed, unit variance)};
each is evaluated at q in {ceil(k/2), k, 2k, p/4, p/2, p} and eps in {0, 0.15, 0.30, 0.50, 1.0}.
In-control run lengths of a Shewhart-type chart are i.i.d. geometric, so ARL0 is estimated from the
signal rate over 3e5 attacked observations per cell, with common random numbers across q and eps.

Inputs:  none.
Outputs: results/factorial_validation.json.
Paper:   Section 4.11 and Fig. 8 (with factorial_table.py and plot_factorial.py).
Usage:   python factorial_validation.py 40   (number of configurations; the paper uses 40;
         about 10 minutes on 2 cores)
"""
import json
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy import stats

from data_gen import make_process
from charts import PCA_T2_Chart
from robust_classifier import RobustLogisticClassifier
from distribution_arl0 import predict
from paths import RESULTS_DIR

P_LEVELS = [30, 50, 80, 120]
K_LEVELS = [3, 5, 8]
RHO_LEVELS = [0.3, 0.55, 0.8]
PI_LEVELS = [0.1, 0.25, 0.5, 0.75]
NOISE_LEVELS = ["gaussian", "t5"]
EPS = [0.0, 0.15, 0.30, 0.50, 1.0]
N_PHASE1 = 3000
N_STREAM = 300_000
CHUNK = 50_000
SHIFT = 1.5
N_CONFIGS = int(sys.argv[1]) if len(sys.argv) > 1 else 32


def sample(n, L, Lc, ns, noise, rng, shift=0.0):
    p, k = L.shape
    if noise == "gaussian":
        z = rng.multivariate_normal(np.zeros(k), Lc, size=n)
        e = rng.standard_normal((n, p))
    else:  # multivariate t with 5 df for the latent factors, t5 noise; both scaled to unit variance
        c = np.sqrt(3.0 / 5.0)
        w = np.sqrt(5.0 / rng.chisquare(5, size=(n, 1)))
        z = rng.multivariate_normal(np.zeros(k), Lc, size=n) * w * c
        e = rng.standard_t(5, size=(n, p)) * c
    z[:, :2] += shift
    return z @ L.T + e * ns


def run_config(args):
    cid, p, k, rho, pi, noise = args
    t0 = time.time()
    rng = np.random.default_rng(10_000 + cid)
    L, Lc, ns = make_process(n_features=p, n_latent=k, rho=rho, seed=cid)
    x_ic = sample(N_PHASE1, L, Lc, ns, noise, rng)
    x_oc = sample(N_PHASE1, L, Lc, ns, noise, rng, shift=SHIFT)
    clf = RobustLogisticClassifier(p, seed=2).fit(
        np.vstack([x_ic, x_oc]), np.r_[np.zeros(N_PHASE1), np.ones(N_PHASE1)], epochs=300, adversarial=False)
    v = np.sign(clf.w)
    qs = sorted({int(np.ceil(k / 2)), k, 2 * k, p // 4, p // 2, p})
    charts = {}
    for q in qs:
        ch = PCA_T2_Chart(n_components=q).fit(x_ic)
        charts[q] = (ch, ch.calibrate_limit(x_ic))
    # Phase II stream with CRN across q and eps
    exceed = {(q, e): 0 for q in qs for e in EPS}
    sum_t2 = {(q, e): 0.0 for q in qs for e in EPS}
    sum_d2 = {(q, e): 0.0 for q in qs for e in EPS}   # sum of squared paired differences T2(eps)-T2(0)
    srng = np.random.default_rng(20_000 + cid)
    for _ in range(N_STREAM // CHUNK):
        x = sample(CHUNK, L, Lc, ns, noise, srng)
        m = srng.random((CHUNK, p)) < pi
        d = v * m
        t2_0 = {q: charts[q][0].statistic(x) for q in qs}
        for e in EPS:
            xa = x + e * d
            for q in qs:
                ch, h = charts[q]
                t2 = t2_0[q] if e == 0 else ch.statistic(xa)
                exceed[(q, e)] += int(np.sum(t2 > h))
                sum_t2[(q, e)] += float(np.sum(t2))
                sum_d2[(q, e)] += float(np.sum((t2 - t2_0[q]) ** 2))
    rows = []
    for q in qs:
        ch, h = charts[q]
        U = ch.pca.components_.T; S_inv = ch.score_cov_inv; Sigma_s = np.linalg.pinv(S_inv)
        base_mean = sum_t2[(q, 0.0)] / N_STREAM
        base_pred, _, _ = predict(U, Sigma_s, S_inv, h, v, 0.0, pi=pi)
        base_sim = N_STREAM / max(exceed[(q, 0.0)], 1)
        a_vec = U.T @ v
        Es = -(U.T @ ch.pca.mean_) - ch.score_mean        # E[s] under the true in-control mean (0): Phase I estimation error
        for e in EPS:
            n_sig = exceed[(q, e)]
            arl = N_STREAM / n_sig if n_sig > 0 else float(N_STREAM)
            # 95% CI for ARL0 from Poisson count of signals
            lo_c, hi_c = stats.chi2.ppf([0.025, 0.975], [2 * n_sig, 2 * n_sig + 2]) / 2 if n_sig > 0 else (0, 3.7)
            arl_pred, Lam, _ = predict(U, Sigma_s, S_inv, h, v, e, pi=pi)
            rows.append(dict(q=q, eps=e, h=float(h), arl0_sim=float(arl),
                             arl0_ci=[float(N_STREAM / hi_c), float(N_STREAM / lo_c) if lo_c > 0 else None],
                             n_signals=n_sig, arl0_dist=float(arl_pred), Lambda=float(Lam),
                             Lambda_empirical=float(sum_t2[(q, e)] / N_STREAM - base_mean),
                             Lambda_se=float(np.sqrt(max(sum_d2[(q, e)] / N_STREAM - (sum_t2[(q, e)] / N_STREAM - base_mean) ** 2, 0) / N_STREAM)),
                             Lambda_with_mean_term=float(Lam + 2 * e * pi * float(a_vec @ S_inv @ Es)),
                             ratio_sim=float(arl / base_sim),
                             ratio_dist=float(arl_pred / base_pred) if np.isfinite(base_pred) and np.isfinite(arl_pred) else None))
    print(f"config {cid} p={p} k={k} rho={rho} pi={pi} {noise} done in {time.time()-t0:.0f}s", flush=True)
    return dict(cid=cid, p=p, k=k, rho=rho, pi=pi, noise=noise, q_values=qs, rows=rows)


def summarise(configs):
    per = []
    mono_viol = 0; mono_tot = 0
    zs = []
    relerr = []
    cells = []
    for c in configs:
        R = c["rows"]
        for e in [0.30, 1.0]:
            sub = [r for r in R if r["eps"] == e]
            rs = [r["ratio_sim"] for r in sub]
            ok = all(r["ratio_dist"] is not None for r in sub)
            per.append(dict(cid=c["cid"], eps=e, p=c["p"], k=c["k"], rho=c["rho"], pi=c["pi"], noise=c["noise"],
                            spearman_lambda_ratio=float(stats.spearmanr([r["Lambda"] / r["h"] for r in sub], rs)[0]),
                            spearman_dist_ratio=float(stats.spearmanr([r["ratio_dist"] for r in sub], rs)[0]) if ok else None,
                            spearman_lambda_abs=float(stats.spearmanr([r["Lambda"] for r in sub], [r["arl0_sim"] for r in sub])[0]),
                            max_effect=float(1 - min(rs))))
        for q in c["q_values"]:
            sub = sorted([r for r in R if r["q"] == q], key=lambda r: r["eps"])
            for a, b in zip(sub[:-1], sub[1:]):
                mono_tot += 1
                if b["arl0_ci"][0] is not None and a["arl0_ci"][1] is not None and b["arl0_ci"][0] > a["arl0_ci"][1]:
                    mono_viol += 1
            for r in sub[1:]:
                if r["Lambda_se"] > 0:
                    zs.append((r["Lambda_empirical"] - r["Lambda_with_mean_term"]) / r["Lambda_se"])
                    if r["Lambda"] >= 0.1:
                        relerr.append(abs(r["Lambda_empirical"] - r["Lambda"]) / r["Lambda"])
                cells.append(dict(noise=c["noise"], lh=r["Lambda"] / r["h"], rs=r["ratio_sim"], rd=r["ratio_dist"]))
    lh = np.array([x["lh"] for x in cells]); rs = np.array([x["rs"] for x in cells])
    material = rs < 0.9
    auc = float(stats.mannwhitneyu(lh[material], lh[~material]).statistic / (material.sum() * (~material).sum())) \
        if 0 < material.sum() < len(material) else None
    rules = {}
    for thr in [0.05, 0.1, 0.2]:
        pred = lh >= thr
        rules[str(thr)] = dict(sensitivity=float(np.mean(pred[material])), specificity=float(np.mean(~pred[~material])))
    # small-Lambda/h regime: how large can the ARL0 loss be?
    small = lh < 0.05
    def dist(x):
        x = np.array([v for v in x if v is not None and np.isfinite(v)])
        return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.percentile(x, 25)),
                    q75=float(np.percentile(x, 75)), min=float(x.min()))
    ratio_err = {}
    for nz in NOISE_LEVELS:
        e_ = [abs(x["rd"] - x["rs"]) for x in cells if x["noise"] == nz and x["rd"] is not None]
        n_fail = sum(1 for x in cells if x["noise"] == nz and x["rd"] is None)
        if e_ or n_fail:
            ratio_err[nz] = dict(median_abs_err=float(np.median(e_)) if e_ else None,
                                 p90_abs_err=float(np.percentile(e_, 90)) if e_ else None, n_undefined=n_fail, n=len(e_) + n_fail)
    by = {}
    for fac in ["p", "k", "rho", "pi", "noise"]:
        by[fac] = {}
        for lev in sorted({d[fac] for d in per}, key=str):
            sel = [d for d in per if d[fac] == lev and d["eps"] == 1.0]
            by[fac][str(lev)] = dict(n=len(sel),
                                     median_spearman_lambda_ratio=float(np.median([d["spearman_lambda_ratio"] for d in sel])),
                                     median_max_effect=float(np.median([d["max_effect"] for d in sel])))
    zs = np.array(zs)
    return dict(
        n_configs=len(configs), n_cells=int(sum(len(c["rows"]) for c in configs)),
        spearman_lambda_ratio_eps030=dist([d["spearman_lambda_ratio"] for d in per if d["eps"] == 0.30]),
        spearman_lambda_ratio_eps100=dist([d["spearman_lambda_ratio"] for d in per if d["eps"] == 1.0]),
        spearman_lambda_abs_eps030=dist([d["spearman_lambda_abs"] for d in per if d["eps"] == 0.30]),
        spearman_lambda_abs_eps100=dist([d["spearman_lambda_abs"] for d in per if d["eps"] == 1.0]),
        spearman_dist_ratio_eps100_gauss=dist([d["spearman_dist_ratio"] for d in per if d["eps"] == 1.0 and d["noise"] == "gaussian"]),
        monotonicity=dict(violations=mono_viol, comparisons=mono_tot),
        lambda_rel_err_ignoring_phase1_mean=dict(n=len(relerr), median=float(np.median(relerr)), p95=float(np.percentile(relerr, 95))),
        lambda_exactness_z=dict(n=int(len(zs)), mean=float(zs.mean()), sd=float(zs.std()), frac_abs_gt_196=float(np.mean(np.abs(zs) > 1.96))),
        pooled_spearman_ratio_vs_lambda_over_h=float(stats.spearmanr(lh, rs)[0]),
        pooled_spearman_by_noise={nz: float(stats.spearmanr([x["lh"] for x in cells if x["noise"] == nz],
                                                             [x["rs"] for x in cells if x["noise"] == nz])[0]) for nz in NOISE_LEVELS},
        material_degradation=dict(n_material=int(material.sum()), n_total=int(len(material)), auc_lambda_over_h=auc, rules=rules,
                                  worst_ratio_when_lambda_over_h_lt_0p05=float(rs[small].min()) if small.any() else None,
                                  n_lambda_over_h_lt_0p05=int(small.sum())),
        dist_ratio_error_by_noise=ratio_err,
        by_factor=by, per_config=per)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    grid = [(p, k, r, pi, nz) for p in P_LEVELS for k in K_LEVELS for r in RHO_LEVELS for pi in PI_LEVELS for nz in NOISE_LEVELS]
    idx = rng.choice(len(grid), size=N_CONFIGS, replace=False)
    jobs = [(i,) + grid[j] for i, j in enumerate(idx)]
    t0 = time.time()
    with Pool(2) as pool:
        configs = pool.map(run_config, jobs, chunksize=1)
    out = dict(design=dict(P=P_LEVELS, K=K_LEVELS, RHO=RHO_LEVELS, PI=PI_LEVELS, NOISE=NOISE_LEVELS, EPS=EPS,
                           N_PHASE1=N_PHASE1, N_STREAM=N_STREAM, master_seed=2026),
               configs=configs, summary=summarise(configs), seconds=time.time() - t0)
    json.dump(out, open(RESULTS_DIR / "factorial_validation.json", "w"), indent=1)
    s = out["summary"]
    print(json.dumps({k: v for k, v in s.items() if k != "per_config"}, indent=1))
