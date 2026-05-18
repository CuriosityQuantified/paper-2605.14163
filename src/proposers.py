"""
§4 — From Coverage to Reliable Local Steps: Proposer Portfolio and Coverage

Implements Assumption 1 (Per-State Local Coverage) and portfolio strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional
import numpy as np

from .tasks import Action, State, Task


# §4, Assumption 1: "there exists a proposer portfolio P_N with |P_N| = poly(N)"
@dataclass
class ProposerPolicy:
    """
    A single proposer policy/prompt in the portfolio.
    
    §4, Assumption 1: "some proposer policy or prompt p_s ∈ P_N satisfies 
    α(s, p_s) := P[LLM(p_s) outputs an action in Sound_x(s)] ≥ α_0 > 0"
    """
    name: str
    sample_fn: Callable[[State, Task, np.random.Generator], Action]
    alpha_fn: Callable[[State], float]  # §4: α(s, p_s) — coverage probability at state s


class ProposerPortfolio:
    """
    §4, Assumption 1: "proposer portfolio P_N with |P_N| = poly(N)"
    
    Implements round-robin assignment over the portfolio as specified in Theorem 1.
    """
    
    def __init__(self, policies: List[ProposerPolicy]):
        self.policies = policies
        # §4, Theorem 1: "round-robin assignment over the proposer portfolio"
        self._next_idx = 0
    
    def sample(
        self,
        state: State,
        task: Task,
        k: int,  # §3: "samples k candidate actions"
        rng: np.random.Generator,
    ) -> List[Action]:
        """
        §4, Theorem 1: "round-robin assignment over the proposer portfolio 
        with k ≥ |P_N| ⌈ln(1/δ_prop)/α_0⌉ proposer calls"
        
        [ASSUMPTION] The theorem uses deterministic round-robin. We implement
        ⌈k / |P_N|⌉ calls per policy with remainder distributed.
        """
        n_policies = len(self.policies)
        base_calls = k // n_policies
        remainder = k % n_policies
        
        calls_per_policy = [base_calls] * n_policies
        for i in range(remainder):
            calls_per_policy[i] += 1
        
        candidates: List[Action] = []
        for policy, n_calls in zip(self.policies, calls_per_policy):
            for _ in range(n_calls):
                action = policy.sample_fn(state, task, rng)
                candidates.append(action)
        
        return candidates
    
    def committee_coverage(self, state: State, k: int) -> float:
        """
        §4, Theorem 1: "α_committee(s) ≥ 1 - (1 - α_0)^{⌊k/|P_N|⌋}"
        
        Computes the theoretical coverage guarantee for the portfolio.
        """
        n_policies = len(self.policies)
        alphas = [p.alpha_fn(state) for p in self.policies]
        alpha_min = min(alphas) if alphas else 0.0
        
        # §4, Theorem 1: exact bound
        floor_div = k // n_policies
        if floor_div == 0:
            return 0.0
        
        return 1.0 - (1.0 - alpha_min) ** floor_div


# §4, Proposition 1 — "proposer distribution is Unif(A) in every world"
class UniformProposer:
    """
    Proposer used in the impossibility demonstration of Proposition 1.
    
    §4, Proposition 1: "the proposer distribution is Unif(A) in every world"
    """
    
    def __init__(self, task: Task):
        self.task = task
    
    def sample(
        self,
        state: State,
        k: int,
        rng: np.random.Generator,
    ) -> List[Action]:
        """Sample k actions uniformly from A(s)."""
        actions = self.task.actions(state)
        if not actions:
            return []
        
        # §4, Proposition 1: "proposer distribution is Unif(A)"
        idxs = rng.choice(len(actions), size=k, replace=True)
        return [actions[i] for i in idxs]
    
    def alpha(self, state: State) -> float:
        """§4, Proposition 1: Unif(A) gives α = |Sound| / |A| = (M-1)/M"""
        actions = self.task.actions(state)
        if not actions:
            return 0.0
        
        # Count sound actions
        sound_count = sum(1 for a in actions if self.task.is_sound(state, a))
        return sound_count / len(actions)


# §6/Appendix F, Proposition 2 — Heterogeneous portfolio
class HeterogeneousPortfolio(ProposerPortfolio):
    """
    Portfolio with families g = 1, ..., G, each with n_g calls.
    
    §6/Appendix F, Proposition 2: "the proposal system contains families g = 1,...,G, 
    with n_g calls from family g"
    """
    
    def __init__(self, families: List[ProposerPolicy]):
        super().__init__(families)
        self.families = families
    
    def oracle_miss(
        self,
        state: State,
        n_g: List[int],  # [UNSPECIFIED] Allocation of calls per family
        q_fn: Callable[[int], float],  # q_g(Z) for each family
    ) -> float:
        """
        §6/Appendix F, Proposition 2: "ε_prop({n_g}; s) = E[∏_g (1 - q_g(Z))^{n_g}]"
        
        [ASSUMPTION] We compute the expectation over a point-mass Z for simplicity.
        The full version requires integrating over the latent distribution.
        """
        product = 1.0
        for g, n in enumerate(n_g):
            q_g = q_fn(g)
            product *= (1.0 - q_g) ** n
        return product
