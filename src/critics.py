"""
§4 — From Coverage to Reliable Local Steps: Critic and Comparator Implementations

Implements Assumption 2 (Efficient Local Identifiability) and Assumption 3
(One-Sided Local Verifier).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from .tasks import Action, State, Task


# §4, Assumption 2(i): "a ∈ Sound_x(s) ⇒ Crit_s(a) never emits a verified rejection"
# §4, Assumption 2(ii): "a ∉ Sound_x(s) ⇒ P[Crit_s(a) = REJECT] ≥ β_0"
class Critic:
    """
    Base class for one-sided critics.
    
    §4, Assumption 2: "there exist polynomial-time randomized procedures Crit_s 
    and Comps and constants β_0, σ_0 > 0"
    """
    
    def critique(
        self,
        state: State,
        action: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> bool:
        """
        Returns True if the critic ACCEPTs the action, False if REJECT.
        
        §4, Assumption 2(i): "a ∈ Sound_x(s) ⇒ Crit_s(a) never emits a verified rejection"
        §4, Assumption 2(ii): "a ∉ Sound_x(s) ⇒ P[Crit_s(a) = REJECT] ≥ β_0"
        
        [ASSUMPTION] The paper assumes critics are one-sided (no false rejections
        of sound actions). We enforce this in all implementations.
        """
        raise NotImplementedError


# §4, Assumption 2(iii): "if a ∈ Sound_x(s) and b ∉ Sound_x(s), 
# then P[Comp_s(a, b) = a] ≥ 1/2 + σ_0"
class Comparator:
    """
    Base class for pairwise comparators.
    
    §4, Assumption 2(iii): Comps(a,b) returns the preferred action.
    """
    
    def compare(
        self,
        state: State,
        action_a: Action,
        action_b: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> Action:
        """
        Returns the preferred action.
        
        §4, Assumption 2(iii): "P[Comp_s(a, b) = a] ≥ 1/2 + σ_0"
        when a is sound and b is not.
        """
        raise NotImplementedError


# §4, Assumption 3 — "One-sided local verifier"
class VerifierCritic(Critic):
    """
    Uses the task's local verifier as the critic.
    
    §4, Corollary 1 (Verifier-backed bridge): "Under Assumptions 1, 2, and 3 
    holds with β_0 = 1 - ν and σ_0 = (1 - ν)/2"
    """
    
    def __init__(self, nu: float = 0.3):  # [UNSPECIFIED] Configurable noise
        """
        §4, Assumption 3: "P[V_x(s, a) = REJECT] ≥ 1 - ν"
        """
        self.nu = nu
    
    def critique(
        self,
        state: State,
        action: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> bool:
        """
        Delegate to the task's verifier.
        
        §4, Assumption 3: "a ∈ Sound_x(s) implies V_x(s, a) = ACCEPT almost surely"
        """
        # The task's verifier already implements the one-sided guarantee
        return task.verifier(state, action, rng)


# Oracle baseline — perfect critic (for upper-bound experiments)
class OracleCritic(Critic):
    """
    Perfect critic with access to ground-truth soundness.
    
    [ASSUMPTION] This is the hidden oracle used for best-of-k upper bounds.
    Real systems do NOT have access to this.
    """
    
    def critique(
        self,
        state: State,
        action: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> bool:
        """Accept iff action is sound (ground truth)."""
        return task.is_sound(state, action)


# §4, Assumption 2 — Noisy critic with Bernoulli rejection
class NoisyCritic(Critic):
    """
    Synthetic critic with configurable rejection edge β.
    
    §4, Assumption 2(ii): "a ∉ Sound_x(s) ⇒ P[Crit_s(a) = REJECT] ≥ β_0"
    """
    
    def __init__(self, beta: float = 0.7):  # [UNSPECIFIED] Configurable
        self.beta = beta
    
    def critique(
        self,
        state: State,
        action: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> bool:
        """
        One-sided noisy critic.
        
        §4, Assumption 2(i): "a ∈ Sound_x(s) ⇒ Crit_s(a) never emits verified rejection"
        §4, Assumption 2(ii): "a ∉ Sound_x(s) ⇒ P[Crit_s(a) = REJECT] ≥ β_0"
        """
        is_sound = task.is_sound(state, action)
        
        if is_sound:
            # One-sided: never reject sound actions
            return True
        else:
            # Reject unsound actions with probability ≥ β
            return rng.random() >= self.beta


# §4, Assumption 2(iii) — Noisy comparator with Bradley-Terry edge
class NoisyComparator(Comparator):
    """
    Synthetic comparator with configurable edge σ.
    
    §4, Assumption 2(iii): "if a ∈ Sound_x(s) and b ∉ Sound_x(s), 
    then P[Comp_s(a, b) = a] ≥ 1/2 + σ_0"
    """
    
    def __init__(self, sigma: float = 0.2):  # [UNSPECIFIED] Configurable
        self.sigma = sigma
    
    def compare(
        self,
        state: State,
        action_a: Action,
        action_b: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> Action:
        """
        §4, Assumption 2(iii): Prefer sound over unsound with edge σ.
        
        [ASSUMPTION] When both are sound or both unsound, we break ties uniformly.
        The theorem only constrains the sound-vs-unsound case.
        """
        sound_a = task.is_sound(state, action_a)
        sound_b = task.is_sound(state, action_b)
        
        if sound_a and not sound_b:
            # a is sound, b is not — prefer a with probability 1/2 + σ
            if rng.random() < (0.5 + self.sigma):
                return action_a
            else:
                return action_b
        elif sound_b and not sound_a:
            # b is sound, a is not — prefer b with probability 1/2 + σ
            if rng.random() < (0.5 + self.sigma):
                return action_b
            else:
                return action_a
        else:
            # Both sound or both unsound — tie break uniformly
            # [UNSPECIFIED] Paper does not specify this case
            return action_a if rng.random() < 0.5 else action_b


# §4, Corollary 1 — Comparator derived from verifier
class VerifierComparator(Comparator):
    """
    Comparator derived from one-sided verifier.
    
    §4, Corollary 1: "the comparator edge is σ_0 = (1 - ν)/2"
    
    Proof strategy from paper: verify both, choose unrejected when exactly one rejected,
    break ties uniformly.
    """
    
    def __init__(self, nu: float = 0.3):
        self.nu = nu
    
    def compare(
        self,
        state: State,
        action_a: Action,
        action_b: Action,
        task: Task,
        rng: np.random.Generator,
    ) -> Action:
        """
        §4, Corollary 1: "Verify both candidates. The sound candidate a is never rejected,
        while b is rejected with probability at least 1 - ν. If b is rejected, choose a;
        if both candidates are accepted, break the tie uniformly at random."
        """
        sound_a = task.is_sound(state, action_a)
        sound_b = task.is_sound(state, action_b)
        
        # Simulate verifier outcomes
        # §4, Assumption 3: sound actions accepted almost surely
        accepted_a = True if sound_a else (rng.random() >= (1 - self.nu))
        accepted_b = True if sound_b else (rng.random() >= (1 - self.nu))
        
        if accepted_a and not accepted_b:
            return action_a
        elif accepted_b and not accepted_a:
            return action_b
        else:
            # Both accepted or both rejected — break uniformly
            # [UNSPECIFIED] Paper only specifies "break ties uniformly"
            return action_a if rng.random() < 0.5 else action_b
