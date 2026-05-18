"""
Unit tests verifying the paper's theoretical inequalities hold under simulated conditions.
"""

import numpy as np
from src.bounds import (
    local_error_bound,
    global_error_bound,
    full_error_bound,
    blind_spot_decomposition,
    oracle_best_of_k,
    common_shock_oracle_miss,
    recovery_ratio,
)


def test_local_error_bound_nonnegative():
    """Local error bound should always be non-negative."""
    for k in [1, 5, 10]:
        for m in [1, 3, 5]:
            for r in [1, 3, 5]:
                bound = local_error_bound(k, m, r, 0.3, 0.7, 0.2)
                assert bound >= 0, f"Negative bound for k={k}, m={m}, r={r}"


def test_global_error_bound_monotonic_in_L():
    """Global bound increases with trajectory depth L."""
    eps = 0.1
    assert global_error_bound(1, eps) < global_error_bound(5, eps)
    assert global_error_bound(5, eps) < global_error_bound(10, eps)


def test_full_error_bound_decreases_with_m():
    """More critics should reduce the identification failure term."""
    base = full_error_bound(5, 8, 1, 5, 0.3, 0.7, 0.2)
    more_critics = full_error_bound(5, 8, 10, 5, 0.3, 0.7, 0.2)
    assert more_critics <= base, "More critics should not increase bound"


def test_blind_spot_floor():
    """Blind-spot mass B should be between 0 and 1."""
    q_samples = np.array([0.0] * 20 + [0.3] * 80)
    eps, B, R_k = blind_spot_decomposition(10, q_samples)
    assert 0 <= B <= 1
    assert 0 <= R_k <= 1
    assert 0 <= eps <= 1
    assert eps >= B, "Total miss should be at least blind-spot floor"


def test_oracle_curve_monotonic():
    """Oracle best-of-k should be non-decreasing in k."""
    q_samples = np.array([0.0] * 10 + [0.3] * 90)
    prev = 0.0
    for k in range(1, 21):
        curr = oracle_best_of_k(k, q_samples)
        assert curr >= prev, f"Oracle curve decreased at k={k}"
        prev = curr


def test_common_shock_floor():
    """Common-shock oracle miss should converge to ρ(1-α) as k → ∞."""
    rho, alpha = 0.2, 0.3
    floor = rho * (1 - alpha)
    large_k = common_shock_oracle_miss(1000, rho, alpha)
    assert abs(large_k - floor) < 0.01, "Should approach common-shock floor"


def test_recovery_ratio_range():
    """Recovery ratio should be between 0 and 1 (or 0 if oracle gap ≤ 0)."""
    assert abs(recovery_ratio(0.7, 0.8, 0.6) - 0.5) < 1e-10
    assert recovery_ratio(0.5, 0.5, 0.5) == 0.0  # No gap
    assert recovery_ratio(0.9, 0.8, 0.6) == 1.0  # System > oracle → clamp to 1.0
