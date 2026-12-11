"""Optimality of the chart-optimal direction sign(leading eigenvector of M).

(1) Brute force over all sign vectors on random 16 x 16 PSD matrices, where the exact maximum of
    v' M v over v in {-1, +1}^p is computable.
(2) Greedy coordinate-flip local search started from the eigenvector direction on the benchmark
    charts, which bounds the value left by the eigenvector heuristic.

Inputs:  none.
Outputs: printed to standard output.
Paper:   Supplementary Section S4.
"""
import numpy as np
import itertools

from data_gen import make_process, sample_in_control
from charts import PCA_T2_Chart
from arl_simulation import BENCHMARKS


def brute_force_optimum(M, p_small):
    best_v, best_val = None, -np.inf
    for bits in itertools.product([-1, 1], repeat=p_small):
        v = np.array(bits)
        val = v @ M @ v
        if val > best_val:
            best_val, best_v = val, v
    return best_v, best_val


def eigenvector_heuristic(M):
    eigvals, eigvecs = np.linalg.eigh(M)
    leading = eigvecs[:, np.argmax(eigvals)]
    return np.sign(leading)


def greedy_local_search(M, v_init, max_passes=5):
    v = v_init.copy()
    p = len(v)
    val = v @ M @ v
    for _ in range(max_passes):
        improved = False
        for i in range(p):
            v[i] *= -1
            new_val = v @ M @ v
            if new_val > val:
                val = new_val
                improved = True
            else:
                v[i] *= -1  # revert
        if not improved:
            break
    return v, val


def main():
    print("=== Part 1: brute-force calibration on small random problems (p=16) ===")
    rng = np.random.default_rng(0)
    gaps = []
    for trial in range(20):
        p_small = 16
        A_rand = rng.standard_normal((p_small, p_small))
        M = A_rand @ A_rand.T  # random PSD matrix
        v_heur = eigenvector_heuristic(M)
        val_heur = v_heur @ M @ v_heur
        v_opt, val_opt = brute_force_optimum(M, p_small)
        gap = (val_opt - val_heur) / val_opt
        gaps.append(gap)
    gaps = np.array(gaps)
    print("Eigenvector-heuristic optimality gap over 20 random p=16 PSD matrices:")
    print(f"  mean gap = {gaps.mean()*100:.2f}%, max gap = {gaps.max()*100:.2f}%, min gap = {gaps.min()*100:.2f}%")

    print("\n=== Part 2: greedy local search from the heuristic, on the paper's actual M matrices ===")
    for bench_name, cfg in BENCHMARKS.items():
        n_features = cfg["n_features"]
        q_true = cfg["n_latent"]
        loadings, latent_cov, noise_scale = make_process(
            n_features=n_features, n_latent=cfg["n_latent"], rho=cfg["rho"], seed=1
        )
        x_ref_ic = sample_in_control(3000, loadings, latent_cov, noise_scale, seed=100)
        chart = PCA_T2_Chart(n_components=q_true).fit(x_ref_ic)
        U_q = chart.pca.components_.T
        Sigma_s_inv = chart.score_cov_inv
        M = U_q @ Sigma_s_inv @ U_q.T

        v_heur = eigenvector_heuristic(M)
        val_heur = v_heur @ M @ v_heur

        v_local, val_local = greedy_local_search(M, v_heur.copy())
        improvement = (val_local - val_heur) / val_heur * 100

        n_flips = int(np.sum(v_heur != v_local))
        print(f"{bench_name} (p={n_features}): heuristic A(q)={val_heur:.4f}, "
              f"local-search A(q)={val_local:.4f} ({improvement:+.2f}%), "
              f"{n_flips} coordinates flipped by local search")


if __name__ == "__main__":
    main()
