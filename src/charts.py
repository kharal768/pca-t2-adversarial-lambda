"""PCA-projected Hotelling T2 chart.

The chart keeps q principal components fitted with the deterministic full SVD, computes
T2 = (s - s_bar)' Sigma_s^+ (s - s_bar) on the scores s, and calibrates its control limit as the
empirical (1 - alpha) quantile of the Phase I statistics (no chi-square assumption).

Inputs:  none.
Outputs: none (library module).
Paper:   chart definition and limit calibration (Section 2.1, Eq. 2).
"""

import numpy as np
from sklearn.decomposition import PCA


class PCA_T2_Chart:
    def __init__(self, n_components=6):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components, svd_solver="full")  # deterministic (no randomized SVD)

    def fit(self, x_ref):
        self.pca.fit(x_ref)
        scores = self.pca.transform(x_ref)
        self.score_mean = scores.mean(axis=0)
        self.score_cov_inv = np.linalg.pinv(np.cov(scores, rowvar=False))
        return self

    def statistic(self, x):
        scores = self.pca.transform(x)
        centered = scores - self.score_mean
        t2 = np.einsum('ij,jk,ik->i', centered, self.score_cov_inv, centered)
        return t2

    def calibrate_limit(self, x_ref, alpha=0.0027):
        """Empirical (1 - alpha) quantile of the in-control reference statistics
        (nonparametric; no chi-square assumption)."""
        t2_ref = self.statistic(x_ref)
        return np.quantile(t2_ref, 1 - alpha)
