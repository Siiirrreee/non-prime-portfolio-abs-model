"""Monte Carlo stress of covenant headroom.

Credit conditions are a monthly default multiplier m_t with log m_t following an
AR(1): log m_t = phi * log m_{t-1} + sigma * e_t. Prepayments move the other way
(p_t = m_t ** -beta). Antithetic pairs (e, -e) cut simulation noise, the same
variance-reduction idea used in the monte-carlo-financial-simulation repo.
"""
from __future__ import annotations

import numpy as np


def simulate_multipliers(n_paths: int, horizon: int, phi: float = 0.85, sigma: float = 0.12,
                         beta: float = 0.5, seed: int = 7, antithetic: bool = True):
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    e = rng.standard_normal((half, horizon))
    if antithetic:
        e = np.vstack([e, -e])
    x = np.zeros_like(e)
    for t in range(horizon):
        prev = x[:, t - 1] if t else 0.0
        x[:, t] = phi * prev + sigma * e[:, t]
    # centre so E[m_t] ~ 1 (lognormal mean correction on the stationary variance)
    var = np.cumsum(phi ** (2 * np.arange(horizon)))[None, :] * sigma ** 2
    log_m = x - 0.5 * var
    return np.exp(log_m), np.exp(-beta * log_m)


def breach_probability(breach: np.ndarray, within: int) -> float:
    return float(breach[:, :within].any(axis=1).mean())
