"""Shared Monte Carlo machinery: benchmark settings, single run-length simulation, gradient wrapper.

BENCHMARKS defines the SECOM-scale (p=100, k=8) and TEP-scale (p=52, k=5) synthetic processes.
run_arl_trial() draws observations one at a time (observation t of trial tau uses seed
1e5 * tau + t), applies the masked sign attack, and returns the index of the first signal,
capped at N_INCONTROL_RUN.

Inputs:  none.
Outputs: none (library module).
Paper:   Monte Carlo procedure (Section 3).
"""

from data_gen import sample_in_control, sample_out_of_control, inject_adversarial

N_INCONTROL_RUN = 3000  # run-length cap: maximum number of observations simulated per trial
BENCHMARKS = {
    "SECOM-scale": dict(n_features=100, n_latent=8, rho=0.55, shift_mag=1.2),
    "TEP-scale": dict(n_features=52, n_latent=5, rho=0.65, shift_mag=1.5),
}



def run_arl_trial(chart, limit, loadings, latent_cov, noise_scale, cfg,
                   epsilon, grad_fn, in_control, seed):
    """Simulate one run length: sample sequentially until the chart
    signals or the run-length cap is hit."""
    rng_seed = seed
    for t in range(1, N_INCONTROL_RUN + 1):
        if in_control:
            x = sample_in_control(1, loadings, latent_cov, noise_scale, seed=rng_seed * 100000 + t)
        else:
            x = sample_out_of_control(1, loadings, latent_cov, noise_scale,
                                       shift_mag=cfg["shift_mag"], seed=rng_seed * 100000 + t)
        if epsilon > 0:
            x = inject_adversarial(x, epsilon, grad_fn, targeted_frac=0.5, seed=rng_seed * 100000 + t)
        stat = chart.statistic(x)[0]
        if stat > limit:
            return t
    return N_INCONTROL_RUN


def build_classifier_grad_fn(clf):
    def grad_fn(x):
        return clf.input_gradient(x)
    return grad_fn
