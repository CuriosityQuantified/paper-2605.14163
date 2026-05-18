"""
§5 — Amplification Along a Trajectory: Theoretical Bound Calculations

Implements Lemma 1 (Adaptive Cumulative-Error Bound), Theorem 2 (Local Error
Decomposition), Lemma 2 (Blind-Spot Floor), and Propositions 2-3 from Appendix F.
"""

from __future__ import annotations

import numpy as np
from typing import Callable, List


# §5, Lemma 1: "Adaptive cumulative-error bound"
def global_error_bound(L: int, epsilon: float) -> float:
    """
    §5, Lemma 1: "if ε_t ≤ ε for all t, then err_x(k, m, r) ≤ L_x · ε"
    
    Parameters:
        L: rank bound (maximum trajectory depth)
        epsilon: uniform local error bound per step
    
    Returns:
        Upper bound on global failure probability.
    """
    return L * epsilon


# §5, Theorem 2: "Local error decomposition"
def local_error_bound(
    k: int,  # §3: number of proposer calls
    m: int,  # §3: number of critic calls per candidate
    r: int,  # §3: number of comparator votes per pair
    alpha: float,  # §4, Assumption 1: minimum coverage probability
    beta: float,  # §4, Assumption 2: critic rejection edge
    sigma: float,  # §4, Assumption 2: comparator preference edge
    use_exponential_approx: bool = True,  # [UNSPECIFIED] Use e^(-β) ≤ 1-β simplification
) -> float:
    """
    §5, Theorem 2: ε_loc(s) ≤ ε_prop(k; s) + k²(1-β)^m e^(-2rσ²)
    
    With the approximation 1-β ≤ e^(-β):
    §5: ε_loc(s) ≤ ε_prop(k; s) + k² e^(-βm - 2rσ²)
    
    Parameters:
        k, m, r: protocol parameters from §3
        alpha: minimum proposer coverage probability (§4, Assumption 1)
        beta: critic rejection probability for unsound actions (§4, Assumption 2)
        sigma: comparator preference edge (§4, Assumption 2)
        use_exponential_approx: if True, use the simplified exponential form
    
    Returns:
        Upper bound on local committee error at a fixed state.
    """
    # §5, Theorem 2: "If the k proposer calls are conditionally independent and each
    # succeeds with probability at least α, then ε_prop(k; s) ≤ (1 - α)^k ≤ e^(-αk)"
    epsilon_prop = np.exp(-alpha * k)
    
    if use_exponential_approx:
        # §5, Theorem 2: simplified form with 1-β ≤ e^(-β)
        epsilon_id = (k ** 2) * np.exp(-beta * m - 2 * r * (sigma ** 2))
    else:
        # §5, Theorem 2: exact form
        epsilon_id = (k ** 2) * ((1 - beta) ** m) * np.exp(-2 * r * (sigma ** 2))
    
    return epsilon_prop + epsilon_id


# §5, Theorem 2 + Lemma 1 combined
def full_error_bound(
    L: int,
    k: int,
    m: int,
    r: int,
    alpha: float,
    beta: float,
    sigma: float,
    use_exponential_approx: bool = True,
) -> float:
    """
    Combined bound: err_x(k,m,r) ≤ L_x · [ε_prop(k) + k²e^(-βm - 2rσ²)]
    
    §5: "if ε_prop(k) + k²e^(-βm - 2rσ²) ≤ δ/L_x, then the full depth-L_x
    protocol fails with probability at most δ"
    """
    local = local_error_bound(k, m, r, alpha, beta, sigma, use_exponential_approx)
    return global_error_bound(L, local)


# §5, "Sizing rule for global success"
def sizing_rule(
    L: int,
    delta: float,
    alpha: float,
    beta: float,
    sigma: float,
    max_budget: int = 10000,  # [UNSPECIFIED] Total call budget constraint
) -> tuple[int, int, int]:
    """
    Greedy search for (k, m, r) satisfying the sizing rule within budget.
    
    §5: "if ε_prop(k) + k²e^(-βm - 2rσ²) ≤ δ/L_x, then global failure ≤ δ"
    
    [UNSPECIFIED] The paper does not provide an explicit optimization algorithm.
    We implement greedy search maximizing success probability subject to budget.
    
    Budget model: total_calls = k + k*m + k*(k-1)*r/2 (Copeland comparisons)
    """
    best = (1, 1, 1)
    best_error = float('inf')
    
    for k in range(1, min(max_budget, 50)):
        for m in range(1, min(max_budget, 20)):
            for r in range(1, min(max_budget, 20)):
                # Rough budget: k proposers + k*m critics + k^2*r comparators
                budget = k + k * m + (k * k) * r
                if budget > max_budget:
                    continue
                
                err = full_error_bound(L, k, m, r, alpha, beta, sigma)
                if err < best_error:
                    best_error = err
                    best = (k, m, r)
    
    return best


# §6, Lemma 2: "Local oracle miss and blind-spot floor"
def blind_spot_decomposition(
    k: int,
    q_samples: np.ndarray,  # samples of q_s(Z) from the latent distribution
) -> tuple[float, float, float]:
    """
    §6, Lemma 2: "ε_prop(k; s) = E[(1 - q_s(Z))^k] = B_s + R_k(s)"
    
    Parameters:
        k: number of proposer calls
        q_samples: array of q_s(Z) values sampled from the latent distribution
    
    Returns:
        (epsilon_prop, B, R_k)
        - epsilon_prop: total oracle miss probability
        - B: blind-spot mass P(q_s(Z) = 0)
        - R_k: finite-sampling residual
    """
    # §6, Lemma 2: "ε_prop(k; s) = E[(1 - q_s(Z))^k]"
    epsilon_prop = np.mean((1.0 - q_samples) ** k)
    
    # §6, Lemma 2: "B_s := P(q_s(Z) = 0)"
    B = np.mean(q_samples == 0.0)
    
    # §6, Lemma 2: "R_k(s) := E[(1 - q_s(Z))^k · 1{q_s(Z) > 0}]"
    mask = q_samples > 0.0
    if np.any(mask):
        R_k = np.mean((1.0 - q_samples[mask]) ** k)
    else:
        R_k = 0.0
    
    return float(epsilon_prop), float(B), float(R_k)


# §6/Appendix F, Proposition 2: "Heterogeneous portfolio oracle miss"
def heterogeneous_blind_spot(
    n_g: List[int],
    q_g: List[float],
) -> float:
    """
    §6/Appendix F, Proposition 2: "ε_prop({n_g}; s) = E[∏_g (1 - q_g(Z))^{n_g}]"
    
    [ASSUMPTION] Point-mass Z version. Full version requires latent distribution.
    """
    product = 1.0
    for n, q in zip(n_g, q_g):
        product *= (1.0 - q) ** n
    return product


# §6/Appendix F, Proposition 3: "Lower-tail bound"
def lower_tail_bound(
    k: int,
    a: float,
    C: float,
) -> float:
    """
    §6/Appendix F, Proposition 3: If P(0 < q_s(Z) ≤ t) ≤ C t^a, then
    R_k(s) ≤ C(a log k / k)^a + k^{-a}
    
    [UNSPECIFIED] Values of a and C for real LLMs. We make them configurable.
    """
    term1 = C * ((a * np.log(k)) / k) ** a
    term2 = k ** (-a)
    return term1 + term2


# §6/Appendix F, Task-level oracle curves
def oracle_best_of_k(
    k: int,
    q_samples: np.ndarray,  # samples of q_P(Z) from latent distribution
) -> float:
    """
    §6/Appendix F: "p_oracle(k; P) = 1 - E[(1 - q_P(Z))^k]"
    
    This is the terminal-output oracle curve used in verifier-backed benchmarks.
    """
    return float(1.0 - np.mean((1.0 - q_samples) ** k))


# §6/Appendix F, Proposition 5: "Common-shock special case"
def common_shock_oracle_miss(
    k: int,
    rho: float,  # probability of shared common fate
    alpha: float,  # marginal success probability
) -> float:
    """
    §6/Appendix F, Section F.5: "With probability ρ, all proposers share a common fate.
    In this branch, the whole committee fails with probability 1-α. With probability
    1-ρ, the proposers act independently..."
    
    ε_prop(k) = ρ(1-α) + (1-ρ)(1-α)^k
    """
    return rho * (1.0 - alpha) + (1.0 - rho) * ((1.0 - alpha) ** k)


# §6/Appendix F, Recovery ratio
def recovery_ratio(
    system_success: float,
    oracle_success: float,
    baseline_success: float,
) -> float:
    """
    Measures how much of the oracle-baseline gap is recovered by the implemented system.
    
    §6: "oracle-gap recovery ratio compares its success to this oracle curve"
    """
    oracle_gap = oracle_success - baseline_success
    if oracle_gap <= 0:
        return 0.0
    system_gap = system_success - baseline_success
    ratio = system_gap / oracle_gap
    # Clamp to [0, 1] — recovery cannot exceed 100% or be negative
    return max(0.0, min(1.0, ratio))
