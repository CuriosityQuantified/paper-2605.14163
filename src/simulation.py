"""
End-to-end simulation runner for verifier-backed committee search.

Demonstrates the theoretical framework on synthetic tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import yaml

from .tasks import SyntheticSWEBenchTask
from .proposers import ProposerPolicy, ProposerPortfolio
from .critics import NoisyCritic, NoisyComparator, OracleCritic, Comparator
from .protocol import CommitteeProtocol
from .evaluate import evaluate_suite, generate_oracle_curve
from .bounds import blind_spot_decomposition, common_shock_oracle_miss, full_error_bound


class OracleComparator(Comparator):
    """Perfect comparator for oracle baselines. [ASSUMPTION] Not in paper — auxiliary."""
    
    def compare(self, state, action_a, action_b, task, rng):
        sound_a = task.is_sound(state, action_a)
        sound_b = task.is_sound(state, action_b)
        if sound_a and not sound_b:
            return action_a
        elif sound_b and not sound_a:
            return action_b
        return action_a if rng.random() < 0.5 else action_b


def build_protocol(config: Dict, use_oracle: bool = False) -> CommitteeProtocol:
    """
    Build a CommitteeProtocol from configuration.
    
    [UNSPECIFIED] Configuration schema is our own design.
    """
    k = config.get("k", 8)
    m = config.get("m", 5)
    r = config.get("r", 5)
    alpha = config.get("alpha", 0.3)
    beta = config.get("beta", 0.7)
    sigma = config.get("sigma", 0.2)
    num_actions = config.get("num_actions", 10)
    
    # Build proposer portfolio
    # §4, Assumption 1: single-family portfolio for simplicity
    def uniform_sample(state, task, rng):
        actions = task.actions(state)
        return rng.choice(actions)
    
    def alpha_fn(state):
        # Simplified: constant coverage probability
        return alpha
    
    policy = ProposerPolicy(name="uniform", sample_fn=uniform_sample, alpha_fn=alpha_fn)
    portfolio = ProposerPortfolio([policy])
    
    # Build critic and comparator
    if use_oracle:
        critic = OracleCritic()
        comparator = OracleComparator()
    else:
        critic = NoisyCritic(beta=beta)
        comparator = NoisyComparator(sigma=sigma)
    
    return CommitteeProtocol(
        k=k,
        m=m,
        r=r,
        proposers=portfolio,
        critic=critic,
        comparator=comparator,
    )


def run_simulation(config_path: str, output_path: Optional[str] = None) -> Dict:
    """
    Run full simulation suite and return results.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Generate synthetic task suite
    # [UNSPECIFIED] Number of tasks configurable
    num_tasks = config.get("num_tasks", 100)
    seed = config.get("seed", 42)
    rng = np.random.default_rng(seed)
    
    tasks = []
    for i in range(num_tasks):
        task_seed = rng.integers(0, 2**31)
        task_rng = np.random.default_rng(task_seed)
        task = SyntheticSWEBenchTask(
            num_actions=config.get("num_actions", 10),
            rank_bound=config.get("rank_bound", 5),
            soundness_rate=config.get("soundness_rate", 0.3),
            rng=task_rng,
        )
        tasks.append(task)
    
    # Build protocols
    system_protocol = build_protocol(config, use_oracle=False)
    oracle_protocol = build_protocol(config, use_oracle=True)
    
    # Evaluate
    results = evaluate_suite(
        tasks=tasks,
        protocol=system_protocol,
        oracle_protocol=oracle_protocol,
        num_trials_per_task=config.get("num_trials_per_task", 10),
        seed=seed,
    )
    
    # Theoretical bounds
    L = config.get("rank_bound", 5)
    k = config.get("k", 8)
    m = config.get("m", 5)
    r = config.get("r", 5)
    alpha = config.get("alpha", 0.3)
    beta = config.get("beta", 0.7)
    sigma = config.get("sigma", 0.2)
    
    theoretical_bound = full_error_bound(L, k, m, r, alpha, beta, sigma)
    
    # Blind spot analysis
    q_samples = np.array([0.0] * 20 + [alpha] * 80)  # 20% blind spot
    eps_prop, B, R_k = blind_spot_decomposition(k, q_samples)
    
    # Common shock analysis
    common_shock = common_shock_oracle_miss(k, rho=0.1, alpha=alpha)
    
    # Oracle curve
    k_values = list(range(1, 17))
    oracle_curve = generate_oracle_curve(k_values, q_samples)
    
    full_results = {
        "config": config,
        "empirical": results,
        "theoretical": {
            "full_error_bound": theoretical_bound,
            "blind_spot_mass": float(B),
            "finite_sampling_residual": float(R_k),
            "common_shock_oracle_miss": common_shock,
        },
        "oracle_curve": {str(k): float(v) for k, v in oracle_curve.items()},
    }
    
    if output_path:
        with open(output_path, "w") as f:
            json.dump(full_results, f, indent=2)
        print(f"Results saved to {output_path}")
    
    return full_results


def main():
    parser = argparse.ArgumentParser(description="Run committee search simulation")
    parser.add_argument("--config", default="configs/base.yaml", help="Config file path")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()
    
    results = run_simulation(args.config, args.output)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
