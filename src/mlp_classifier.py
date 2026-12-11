"""One-hidden-layer MLP interpretation classifier (tanh units), trained by manual backpropagation.

Used to check whether the linear-classifier findings (dimension reduction dominates classifier
training; FGSM and PGD coincide) carry over to a nonlinear interpretation classifier.

Inputs:  none.
Outputs: none (library module).
Paper:   nonlinear classifier (Sections 2.9 and 4.7).
"""

import numpy as np


def _tanh(z):
    return np.tanh(z)


def _tanh_grad(z):
    return 1 - np.tanh(z) ** 2


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SmallMLPClassifier:
    def __init__(self, n_features, n_hidden=16, lr=0.05, l2=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.1, size=(n_features, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 0.1, size=(n_hidden,))
        self.b2 = 0.0
        self.lr = lr
        self.l2 = l2

    def _forward(self, x):
        z1 = x @ self.W1 + self.b1
        h = _tanh(z1)
        z2 = h @ self.W2 + self.b2
        p = _sigmoid(z2)
        return z1, h, z2, p

    def predict_proba(self, x):
        return self._forward(x)[3]

    def predict(self, x, thresh=0.5):
        return (self.predict_proba(x) >= thresh).astype(int)

    def accuracy(self, x, y):
        return (self.predict(x) == y).mean()

    def _grad_wrt_input(self, x, y):
        z1, h, z2, p = self._forward(x)
        dz2 = p - y                          # (n,)
        dh = np.outer(dz2, self.W2)          # (n, hidden)
        dz1 = dh * _tanh_grad(z1)            # (n, hidden)
        dx = dz1 @ self.W1.T                 # (n, features)
        return dx

    def input_gradient(self, x):
        # gradient of the predicted logit wrt input, for attack construction
        z1, h, z2, p = self._forward(x)
        dh = np.outer(np.ones(len(x)), self.W2)
        dz1 = dh * _tanh_grad(z1)
        dx = dz1 @ self.W1.T
        return dx

    def _grad_wrt_params(self, x, y):
        n = len(y)
        z1, h, z2, p = self._forward(x)
        dz2 = p - y
        grad_W2 = h.T @ dz2 / n + self.l2 * self.W2
        grad_b2 = dz2.mean()
        dh = np.outer(dz2, self.W2)
        dz1 = dh * _tanh_grad(z1)
        grad_W1 = x.T @ dz1 / n + self.l2 * self.W1
        grad_b1 = dz1.mean(axis=0)
        return grad_W1, grad_b1, grad_W2, grad_b2

    def fit(self, x, y, epochs=300, adversarial=False, epsilon=0.5, method="fgsm", pgd_steps=7,
            pgd_step_size=None, targeted_frac=0.5, mask_seed=0):
        # targeted_frac matched to the evaluation-time attack (see
        # robust_classifier.RobustLogisticClassifier.fit for the rationale).
        if pgd_step_size is None:
            pgd_step_size = epsilon / 4
        rng = np.random.default_rng(mask_seed)
        for _ in range(epochs):
            x_train, y_train = x, y
            if adversarial and method == "fgsm":
                g = self._grad_wrt_input(x, y)
                mask = rng.random(x.shape) < targeted_frac
                x_adv = x + epsilon * np.sign(g) * mask
                x_train = np.vstack([x, x_adv]); y_train = np.concatenate([y, y])
            elif adversarial and method == "pgd":
                x_adv = x.copy()
                for _ in range(pgd_steps):
                    g = self._grad_wrt_input(x_adv, y)
                    mask = rng.random(x.shape) < targeted_frac
                    x_adv = x_adv + pgd_step_size * np.sign(g) * mask
                    x_adv = np.clip(x_adv, x - epsilon, x + epsilon)
                x_train = np.vstack([x, x_adv]); y_train = np.concatenate([y, y])
            gW1, gb1, gW2, gb2 = self._grad_wrt_params(x_train, y_train)
            self.W1 -= self.lr * gW1; self.b1 -= self.lr * gb1
            self.W2 -= self.lr * gW2; self.b2 -= self.lr * gb2
        return self
