"""Per-factor summary and Lambda/h bands of the factorial validation.

Inputs:  results/factorial_validation.json.
Outputs: results/factorial_table.json.
Paper:   Table 7 (Lambda/h bands); Supplementary Table S3 (by factor level).
"""
import json
import numpy as np
from scipy import stats
from paths import RESULTS_DIR

d = json.load(open(RESULTS_DIR / "factorial_validation.json"))
cfgs = d["configs"]


def cfg_stats(c, eps):
    sub = [r for r in c["rows"] if r["eps"] == eps]
    rs = [r["ratio_sim"] for r in sub]
    out = dict(sp_lam=stats.spearmanr([r["Lambda"] / r["h"] for r in sub], rs)[0],
               sp_abs=stats.spearmanr([r["Lambda"] for r in sub], [r["arl0_sim"] for r in sub])[0])
    errs = [abs(r["ratio_dist"] - r["ratio_sim"]) for r in sub if r["ratio_dist"] is not None]
    out["n_undef"] = sum(r["ratio_dist"] is None for r in sub)
    out["dist_err"] = float(np.median(errs)) if errs else np.nan
    return out


rows = []
for fac, levels in [("p", [30, 50, 80, 120]), ("k", [3, 5, 8]), ("rho", [0.3, 0.55, 0.8]),
                    ("pi", [0.1, 0.25, 0.5, 0.75]), ("noise", ["gaussian", "t5"])]:
    for lev in levels:
        sel = [c for c in cfgs if c[fac] == lev]
        st = [cfg_stats(c, 0.30) for c in sel]
        g = [cfg_stats(c, 0.30) for c in sel if c["noise"] == "gaussian"]
        rows.append(dict(factor=fac, level=lev, n=len(sel),
                         median_sp_lambda_ratio=float(np.median([s["sp_lam"] for s in st])),
                         median_sp_lambda_abs=float(np.median([s["sp_abs"] for s in st])),
                         median_dist_ratio_err_gauss=float(np.nanmedian([s["dist_err"] for s in g])) if g else None))
cells = [(c["noise"], r["Lambda"] / r["h"], r["ratio_sim"]) for c in cfgs for r in c["rows"] if r["eps"] > 0]
bands = []
for lo, hi in [(0, 0.003), (0.003, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, np.inf)]:
    b = dict(lo=lo, hi=None if np.isinf(hi) else hi)
    for nz in ["gaussian", "t5"]:
        x = np.array([r for n, l, r in cells if n == nz and lo <= l < hi])
        b[nz] = dict(n=int(len(x)), min=float(x.min()), median=float(np.median(x)), max=float(x.max()))
    bands.append(b)
json.dump(dict(by_factor=rows, bands=bands), open(RESULTS_DIR / "factorial_table.json", "w"), indent=1)
for r in rows:
    print(r)
for b in bands:
    print(b)
