"""Probability metrics for training and held-out evaluation."""

import torch


def kl_divergence(observed, log_predicted):
    """Return per-circuit KL divergence with zero contribution from unobserved outcomes."""
    return (torch.special.xlogy(observed, observed) - observed * log_predicted).sum(dim=1)


def measure(predicted, counts):
    """Return per-circuit metrics from predicted probabilities and target counts."""
    counts = counts.to(predicted.dtype)
    shots = counts.sum(dim=1, keepdim=True)
    observed = counts / shots
    safe = predicted.clamp_min(torch.finfo(predicted.dtype).eps)
    log_predicted = safe.log()
    error = observed - predicted
    pearson = (shots * error.square() / safe).sum(dim=1)
    return {
        "kl": kl_divergence(observed, log_predicted),
        "mse": error.square().mean(dim=1),
        "pearson_chi2": pearson,
        "reduced_chi2": pearson / (observed.size(1) - 1),
        # Omit the multinomial coefficient from the per-shot negative log-likelihood
        "nll_per_shot": -(observed * log_predicted).sum(dim=1),
        "tvd": error.abs().sum(dim=1) / 2,
    }
