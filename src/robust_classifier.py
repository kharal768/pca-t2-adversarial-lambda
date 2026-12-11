"""Logistic-regression out-of-control interpretation classifier.

Trained by standard empirical risk minimization, FGSM-augmented training or PGD-augmented
training. Implemented directly so that input gradients are available in closed form, both for
training-time perturbations and for the evaluation-time attack direction sign(grad).

Inputs:  none.
Outputs: none (library module).
Paper:   interpretation classifier and training regimes (Section 2.2, Algorithm 1).
"""

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class RobustLogisticClassifier:
    def __init__(self, n_features, lr=0.05, l2=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, size=n_features)
        self.b = 0.0
        self.lr = lr
        self.l2 = l2

    def _grad_wrt_input(self, x, y):
        """dL/dx for a single batch, used both to craft FGSM examples and
        to report training-time robustness diagnostics."""
        z = x @ self.w + self.b
        p = _sigmoid(z)
        # dL/dz = p - y ; dz/dx = w
        return np.outer(p - y, self.w)

    def _grad_wrt_params(self, x, y):
        z = x @ self.w + self.b
        p = _sigmoid(z)
        err = p - y
        grad_w = x.T @ err / len(y) + self.l2 * self.w
        grad_b = err.mean()
        return grad_w, grad_b

    def fit(self, x, y, epochs=200, adversarial=False, epsilon=0.5, method="fgsm", pgd_steps=7,
            pgd_step_size=None, targeted_frac=0.5, mask_seed=0):
        """method: 'none' (standard ERM), 'fgsm' (single-step augmentation),
        or 'pgd' (multi-step projected gradient augmentation, Madry et al. 2018),
        the stronger and more recent adversarial-training procedure.

        targeted_frac: fraction of channels perturbed on each training-time
        adversarial example, redrawn every epoch (and every PGD step). This is
        matched to the evaluation-time attack's targeted_frac (data_gen.inject_adversarial,
        called with targeted_frac=0.5 throughout the simulation code) so that
        adversarial training is evaluated against the same threat model it was
        trained against, rather than a full-channel (targeted_frac=1.0) attack
        it never saw."""
        if pgd_step_size is None:
            pgd_step_size = epsilon / 4
        rng = np.random.default_rng(mask_seed)
        for _ in range(epochs):
            x_train, y_train = x, y
            if adversarial and method == "fgsm":
                g = self._grad_wrt_input(x, y)
                mask = rng.random(x.shape) < targeted_frac
                x_adv = x + epsilon * np.sign(g) * mask
                x_train = np.vstack([x, x_adv])
                y_train = np.concatenate([y, y])
            elif adversarial and method == "pgd":
                x_adv = x.copy()
                for _ in range(pgd_steps):
                    g = self._grad_wrt_input(x_adv, y)
                    mask = rng.random(x.shape) < targeted_frac
                    x_adv = x_adv + pgd_step_size * np.sign(g) * mask
                    # project back into the epsilon-ball around x (L_inf)
                    x_adv = np.clip(x_adv, x - epsilon, x + epsilon)
                x_train = np.vstack([x, x_adv])
                y_train = np.concatenate([y, y])
            grad_w, grad_b = self._grad_wrt_params(x_train, y_train)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, x):
        return _sigmoid(x @ self.w + self.b)

    def predict(self, x, thresh=0.5):
        return (self.predict_proba(x) >= thresh).astype(int)

    def input_gradient(self, x):
        """Gradient of the predicted logit w.r.t. input, used to build
        the FGSM attack at evaluation time (sign(grad) direction)."""
        p = self.predict_proba(x)
        return np.outer(p, self.w)

    def accuracy(self, x, y):
        return (self.predict(x) == y).mean()
