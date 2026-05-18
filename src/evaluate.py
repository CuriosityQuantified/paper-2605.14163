"""
§6 — Oracle Curves, Recovery Ratios, and Benchmarking Metrics

Implements the evaluation framework for verifier-backed committee search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from .tasks import Task
from .protocol import CommitteeProtocol, ProtocolResult
from .bounds import oracle_best_of_k, recovery_ratio


@dataclass
class BenchmarkMetrics:
    """
    §6: "The literature increasingly evaluates models and systems using pass@1,
    best-of-N, pass@k, oracle selection, verifier selection, and budgeted success."
    """
    p1: float  # §6: "pass@1 measures one-shot generation"
    p_oracle_k: float  # §6: "oracle best-of-k measures whether a correct solution appears"
    p_system_kmr: float  # §6: "implemented system success measures how much of the oracle gap is recovered"
    recovery: float  # §6: "oracle-gap recovery ratio"
    blind_spot_mass: float  # §6: "residual oracle failure estimates blind-spot mass"
    token_budget: int  # [UNSPECIFIED] Estimated total token/call budget
    num_trials: int


def evaluate_single_task(
    task: Task,
    protocol: CommitteeProtocol,
    oracle_protocol: CommitteeProtocol,  # uses OracleCritic for best-of-k
    num_trials: int,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate a single task instance over multiple random seeds.
    
    [UNSPECIFIED] The paper does not specify evaluation protocol details.
    We average over independent RNG seeds for variance reduction.
    """
    rng = np.random.default_rng(seed)
    
    successes = 0
    oracle_successes = 0
    baseline_successes = 0
    
    for trial in range(num_trials):
        trial_rng = np.random.default_rng(rng.integers(0, 2**31))
        
        # System evaluation
        result = protocol.run(task, trial_rng)
        if result.success:
            successes += 1
        
        # Oracle best-of-k evaluation
        oracle_result = oracle_protocol.run(task, trial_rng)
        if oracle_result.success:
            oracle_successes += 1
    
    return {
        "system_rate": successes / num_trials,
        "oracle_rate": oracle_successes / num_trials,
    }


def evaluate_suite(
    tasks: List[Task],
    protocol: CommitteeProtocol,
    oracle_protocol: CommitteeProtocol,
    baseline_protocol: Optional[CommitteeProtocol] = None,  # k=1 for pass@1
    num_trials_per_task: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate a suite of tasks, computing the four recommended metrics.
    
    §6: "Our framework suggests a unified reporting scheme:
    p_1(P), p_oracle(K; P), p_system(K, m, r; P), Rec(K, m, r; P)"
    """
    rng = np.random.default_rng(seed)
    
    system_successes = 0
    oracle_successes = 0
    baseline_successes = 0
    total = 0
    
    for task in tasks:
        for trial in range(num_trials_per_task):
            trial_rng = np.random.default_rng(rng.integers(0, 2**31))
            
            # System
            result = protocol.run(task, trial_rng)
            if result.success:
                system_successes += 1
            total += 1
            
            # Oracle
            oracle_result = oracle_protocol.run(task, trial_rng)
            if oracle_result.success:
                oracle_successes += 1
            
            # Baseline (k=1, or provided)
            if baseline_protocol:
                baseline_result = baseline_protocol.run(task, trial_rng)
                if baseline_result.success:
                    baseline_successes += 1
            else:
                # §6: pass@1 is system with k=1, no critics/comparators
                baseline_successes += 0  # Placeholder — would need separate baseline
    
    p_system = system_successes / total if total > 0 else 0.0
    p_oracle = oracle_successes / total if total > 0 else 0.0
    p_baseline = baseline_successes / total if total > 0 else 0.0
    
    rec = recovery_ratio(p_system, p_oracle, p_baseline)
    
    # §6: "residual oracle failure estimates blind-spot mass"
    blind_spot = 1.0 - p_oracle
    
    return {
        "p_system": p_system,
        "p_oracle": p_oracle,
        "p_baseline": p_baseline,
        "recovery_ratio": rec,
        "blind_spot_mass": blind_spot,
        "num_evaluations": total,
    }


def generate_oracle_curve(
    k_values: List[int],
    q_samples: np.ndarray,
) -> Dict[int, float]:
    """
    Generate oracle best-of-k curve for plotting.
    
    §6/Appendix F: "p_oracle(k; P) = 1 - E[(1 - q_P(Z))^k]"
    """
    curve = {}
    for k in k_values:
        curve[k] = oracle_best_of_k(k, q_samples)
    return curve
