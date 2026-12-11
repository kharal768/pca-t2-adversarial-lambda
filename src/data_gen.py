"""Synthetic multivariate process generator.

Sensor channels are driven by a small number of equicorrelated latent process states plus
channel noise: x = L z + e, z ~ N(0, rho 11' + (1 - rho) I_k), e_i ~ N(0, d_i^2), d_i ~ U(0.3, 0.6).
Faults are mean shifts on latent states; the attack is a bounded, masked sign perturbation.

Inputs:  none (all randomness is seeded).
Outputs: none (library module).
Paper:   data-generating process (Section 2.1, Eq. 1) and attack model (Section 2.3).
"""

import numpy as np


def make_process(n_features=40, n_latent=6, rho=0.6, seed=0):
    """Build a random loading matrix and latent-factor covariance so that
    observed sensor channels are correlated through a small number of
    underlying process states, matching the low-intrinsic-rank structure
    reported for SECOM and TEP sensor arrays."""
    rng = np.random.default_rng(seed)
    loadings = rng.normal(0, 1, size=(n_features, n_latent))
    latent_cov = rho * np.ones((n_latent, n_latent)) + (1 - rho) * np.eye(n_latent)
    noise_scale = rng.uniform(0.3, 0.6, size=n_features)
    return loadings, latent_cov, noise_scale


def sample_in_control(n_samples, loadings, latent_cov, noise_scale, seed=0):
    rng = np.random.default_rng(seed)
    n_features, n_latent = loadings.shape
    z = rng.multivariate_normal(np.zeros(n_latent), latent_cov, size=n_samples)
    x = z @ loadings.T + rng.normal(0, 1, size=(n_samples, n_features)) * noise_scale
    return x


def sample_out_of_control(n_samples, loadings, latent_cov, noise_scale,
                           shift_mag=1.5, shift_dirs=(0, 1), seed=0):
    """Injects a mean shift along a subset of latent process directions,
    the standard fault model used in Hotelling T2 / MEWMA ARL studies."""
    rng = np.random.default_rng(seed)
    n_features, n_latent = loadings.shape
    z = rng.multivariate_normal(np.zeros(n_latent), latent_cov, size=n_samples)
    for d in shift_dirs:
        z[:, d] += shift_mag
    x = z @ loadings.T + rng.normal(0, 1, size=(n_samples, n_features)) * noise_scale
    return x


def inject_adversarial(x, epsilon, grad_fn, targeted_frac=1.0, seed=0):
    """FGSM-style bounded perturbation: x' = x + epsilon * sign(grad),
    applied to a fraction of channels/samples to emulate partial sensor
    compromise rather than a full-channel attack."""
    rng = np.random.default_rng(seed)
    grads = grad_fn(x)
    mask = rng.random(x.shape) < targeted_frac
    x_adv = x + epsilon * np.sign(grads) * mask
    return x_adv
