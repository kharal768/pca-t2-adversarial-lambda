"""Check that the attack mask is independent of the sensor values.

The mask of observation t is drawn from a generator seeded with the same integer as the
observation. This script measures the largest absolute Pearson correlation, over channels, between
sensor values and mask indicators for that design and for truly independent streams.

Inputs:  none.
Outputs: results/mask_independence_check.json.
Paper:   Section 3, "Computational details".
"""
import json
import numpy as np

from data_gen import make_process, sample_in_control
from arl_simulation import BENCHMARKS
from paths import RESULTS_DIR

N_DRAWS = 20_000
PI = 0.5


def max_abs_r(X, M):
    return float(np.max(np.abs([np.corrcoef(X[:, j], M[:, j])[0, 1] for j in range(X.shape[1])])))


out = {"n_draws": N_DRAWS, "pi": PI}
for bench, cfg in BENCHMARKS.items():
    p = cfg["n_features"]
    L, Lc, ns = make_process(n_features=p, n_latent=cfg["n_latent"], rho=cfg["rho"], seed=0)
    X, M_same = [], []
    for s in range(N_DRAWS):
        seed = 9000 * 100000 + s + 1                       # same seeding scheme as the simulations
        X.append(sample_in_control(1, L, Lc, ns, seed=seed)[0])
        M_same.append(np.random.default_rng(seed).random(p) < PI)
    X = np.array(X)
    M_same = np.array(M_same, float)
    M_indep = (np.random.default_rng(123456789).random((N_DRAWS, p)) < PI).astype(float)
    out[bench] = {"p": p,
                  "max_abs_r_same_seed": max_abs_r(X, M_same),
                  "max_abs_r_independent": max_abs_r(X, M_indep),
                  "reference_4_over_sqrt_n": 4 / np.sqrt(N_DRAWS)}
    print(bench, out[bench])
json.dump(out, open(RESULTS_DIR / "mask_independence_check.json", "w"), indent=1)
