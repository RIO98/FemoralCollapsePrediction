# Adapted from Novartis/torchsurv (https://github.com/Novartis/torchsurv)
# Copyright (c) 2024 Novartis - MIT License. See THIRD_PARTY_NOTICES.md.

import sys
import warnings

import torch


def neg_partial_log_likelihood(
    log_hz: torch.Tensor,
    event: torch.Tensor,
    time: torch.Tensor,
    ties_method: str = "efron",
    reduction: str = "mean",
    checks: bool = True,
) -> torch.Tensor:
    """Compute the negative partial log-likelihood for the Cox proportional hazards model.

    Args:
        log_hz: Log relative hazards of shape (N,).
        event: Event indicators of shape (N,), True/1 if event occurred.
        time: Event or censoring times of shape (N,).
        ties_method: Tie handling method, either "efron" or "breslow".
        reduction: Reduction over events, either "mean" or "sum".
        checks: Whether to validate input types, shapes, and values.

    Returns:
        Scalar negative partial log-likelihood tensor.
    """
    if checks:
        _check_inputs(log_hz, event, time)

    order = torch.argsort(time)
    time_sorted = time[order]
    event_sorted = event[order].bool()
    log_hz_sorted = log_hz[order]

    if not event_sorted.any():
        warnings.warn('All samples in batch are censored; returning zero Cox loss.')
        return log_hz.sum() * 0.0

    time_unique = torch.unique_consecutive(time_sorted)
    if time_unique.numel() == time_sorted.numel():
        pll = _partial_likelihood_cox(log_hz_sorted, event_sorted)
    else:
        warnings.warn(f"Ties in event time detected; using {ties_method}'s method.")
        if ties_method == "efron":
            pll = _partial_likelihood_efron(log_hz_sorted, event_sorted, time_sorted, time_unique)
        elif ties_method == "breslow":
            pll = _partial_likelihood_breslow(log_hz_sorted, event_sorted, time_sorted)
        else:
            raise ValueError('ties_method must be one of ["efron", "breslow"].')

    pll = -pll
    reduction_lower = reduction.lower()
    if reduction_lower == "mean":
        return pll.nanmean()
    if reduction_lower == "sum":
        return pll.sum()
    raise ValueError("reduction must be one of ['mean', 'sum'].")


def _partial_likelihood_cox(log_hz_sorted: torch.Tensor, event_sorted: torch.Tensor) -> torch.Tensor:
    """Vectorized Cox partial log-likelihood without ties."""
    log_denominator = torch.logcumsumexp(log_hz_sorted.flip(0), dim=0).flip(0)
    return (log_hz_sorted - log_denominator)[event_sorted]


def _partial_likelihood_efron(
    log_hz_sorted: torch.Tensor,
    event_sorted: torch.Tensor,
    time_sorted: torch.Tensor,
    time_unique: torch.Tensor,
) -> torch.Tensor:
    """Efron approximation of Cox partial log-likelihood with tied event times."""
    device = log_hz_sorted.device
    num_unique = time_unique.numel()

    event_groups = [torch.where((time_sorted == time_unique[j]) & event_sorted)[0] for j in range(num_unique)]
    risk_sets = [torch.where(time_sorted >= time_unique[j])[0] for j in range(num_unique)]

    counts = torch.tensor([len(g) for g in event_groups], device=device)
    include = counts > 0

    log_num = torch.stack([torch.sum(log_hz_sorted[g]) for g in event_groups])
    denom_naive = torch.stack([torch.sum(torch.exp(log_hz_sorted[r])) for r in risk_sets])
    denom_ties = torch.stack([torch.sum(torch.exp(log_hz_sorted[g])) for g in event_groups])

    efron_terms = []
    for j in range(num_unique):
        m_j = int(counts[j].item())
        if m_j == 0:
            efron_terms.append(log_hz_sorted.new_zeros(()))
            continue
        fracs = torch.arange(m_j, device=device, dtype=log_hz_sorted.dtype) / m_j
        efron_terms.append(torch.sum(torch.log(denom_naive[j] - fracs * denom_ties[j])))

    log_denom_efron = torch.stack(efron_terms)
    return (log_num - log_denom_efron)[include]


def _partial_likelihood_breslow(
    log_hz_sorted: torch.Tensor,
    event_sorted: torch.Tensor,
    time_sorted: torch.Tensor,
) -> torch.Tensor:
    """Differentiable vectorized Breslow partial log-likelihood with ties."""
    # Reverse cumulative logsumexp gives risk-set log denominators in O(N).
    log_cumsum_rev = torch.logcumsumexp(log_hz_sorted.flip(0), dim=0).flip(0)
    _, inverse, counts = torch.unique_consecutive(time_sorted, return_inverse=True, return_counts=True)
    # Tied subjects share the risk set starting at the first index of their time group.
    group_starts = torch.cumsum(counts, dim=0) - counts
    log_denominator = log_cumsum_rev[group_starts[inverse]]
    return (log_hz_sorted - log_denominator)[event_sorted]


def _check_inputs(log_hz: torch.Tensor, event: torch.Tensor, time: torch.Tensor):
    """Validate Cox loss inputs using vectorized tensor checks to avoid per-element sync."""
    if not isinstance(log_hz, torch.Tensor):
        raise TypeError("Input 'log_hz' must be a tensor.")
    if not isinstance(event, torch.Tensor):
        raise TypeError("Input 'event' must be a tensor.")
    if not isinstance(time, torch.Tensor):
        raise TypeError("Input 'time' must be a tensor.")

    if log_hz.shape[0] != event.shape[0]:
        raise ValueError("Length mismatch: 'log_hz' and 'event' must have the same length.")
    if time.shape[0] != event.shape[0]:
        raise ValueError("Length mismatch: 'time' must have the same length as 'event'.")

    if bool((time < 0).any()):
        raise ValueError("All elements in 'time' must be non-negative.")

    if event.dtype != torch.bool and bool(((event != 0) & (event != 1)).any()):
        raise ValueError("Input 'event' must contain only boolean or binary (0/1) values.")


if __name__ == "__main__":
    import doctest

    results = doctest.testmod()
    if results.failed == 0:
        print("All tests passed.")
    else:
        print("Some doctests failed.")
        sys.exit(1)
