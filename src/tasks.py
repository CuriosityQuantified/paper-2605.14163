"""
§3 — Verifier-Backed Committee Search: Valid State System Definitions

Implements the formal setting from Definition 1 (Valid State System with Progress)
and Definition 2 (Progressing-Sound Actions).

Citation convention: every non-trivial decision anchored to paper section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Set
import numpy as np


# §3, Definition 1 — "A state represents a partial reasoning object"
@dataclass(frozen=True)
class State:
    """
    Valid state in the reasoning trajectory.
    
    §3: "A state represents a partial reasoning object, such as an intermediate 
    proof state or a partially written program together with its current specification."
    """
    content: str  # [UNSPECIFIED] Exact representation — we use string for generality
    rank: int  # §3, Definition 1: "distance from solution", d_x(s) = 0 for terminal
    valid: bool  # §3: "validity means that some correct completion remains possible"
    terminal: bool  # §3: "Terminal states are accepted by the verifier"
    metadata: Dict = field(default_factory=dict)  # [UNSPECIFIED] Task-specific extras


# §3, Definition 1 — "an action a ∈ A(s) leads to the next state"
@dataclass(frozen=True)
class Action:
    """Atomic move from one state to another."""
    content: str
    metadata: Dict = field(default_factory=dict)


# §3, Definition 2 — "progressing-sound actions"
class Task(Protocol):
    """
    Protocol for a verifier-backed reasoning task.
    
    §3, Definition 1: "A valid state system is a tuple containing S_x, s_0(x), 
    Valid_x, Term_x, and action sets A(s)..."
    """
    
    def initial_state(self) -> State:
        """§3: "s_0(x) ∈ Valid_x be the initial state"""
        ...
    
    def valid_states(self, state: State) -> Set[State]:
        """§3: "Valid_x ⊆ S_x be the set of valid states"""
        ...
    
    def terminal_states(self) -> Set[State]:
        """§3: "Term_x ⊆ Valid_x be the set of terminal states"""
        ...
    
    def actions(self, state: State) -> List[Action]:
        """§3: "action sets A(s) where an action a ∈ A(s) leads to the next state"""
        ...
    
    def transition(self, state: State, action: Action, rng: np.random.Generator) -> State:
        """§3: "s*_a obtained by using a from s"
        
        [ASSUMPTION] Deterministic transitions are common but not required.
        We allow stochastic transitions to model noisy execution.
        """
        ...
    
    def verifier(self, state: State, action: Action, rng: np.random.Generator) -> bool:
        """
        §4, Assumption 3: One-sided local verifier V_x(s, a) ∈ {ACCEPT, REJECT}
        
        Returns True for ACCEPT, False for REJECT.
        §4: "a ∈ Sound_x(s) implies V_x(s, a) = ACCEPT almost surely"
        """
        ...
    
    def is_sound(self, state: State, action: Action) -> bool:
        """
        §3, Definition 2: "an action a ∈ A(s) is progressing-sound if s*_a ∈ Valid_x 
        and d_x(s*_a) < d_x(s)"
        
        [ASSUMPTION] We require access to ground-truth soundness for oracle baselines.
        In practice this is hidden; only the verifier signal is available.
        """
        ...
    
    def rank_bound(self) -> int:
        """§3, Definition 1: "rank function d_x: Valid_x → {0, 1, ..., L_x}"""
        ...


# §3 — SWE-bench as a concrete task family
class SyntheticSWEBenchTask:
    """
    Synthetic task capturing structural properties of SWE-bench.
    
    §3: "In SWE-bench, the state contains the current repository worktree, 
    the issue, and the visible tests."
    
    [UNSPECIFIED] We do NOT implement actual GitHub issue resolution.
    This is a mathematical abstraction for simulation.
    """
    
    def __init__(
        self,
        num_actions: int = 10,  # [UNSPECIFIED] Configurable task size
        rank_bound: int = 5,   # [UNSPECIFIED] Trajectory depth
        soundness_rate: float = 0.3,  # [UNSPECIFIED] Base rate of sound actions
        hidden_test_pass_rate: float = 0.7,  # [UNSPECIFIED] Verifier correlation
        rng: Optional[np.random.Generator] = None,
    ):
        self.num_actions = num_actions
        self._rank_bound = rank_bound
        self.soundness_rate = soundness_rate
        self.hidden_test_pass_rate = hidden_test_pass_rate
        self.rng = rng or np.random.default_rng()
        
        # §6: latent subpopulation model — each task instance has hidden parameters
        self._theta = self.rng.integers(0, num_actions)  # hidden parameter (like Proposition 1)
        self._sound_actions = set(range(num_actions)) - {self._theta}
    
    def initial_state(self) -> State:
        """§3: "s_0(x) ∈ Valid_x be the initial state"""
        return State(
            content="initial",
            rank=self._rank_bound,
            valid=True,
            terminal=False,
        )
    
    def actions(self, state: State) -> List[Action]:
        """§3: "action sets A(s)"
        
        In SWE-bench, actions are candidate code edits.
        """
        return [Action(content=f"edit_{i}") for i in range(self.num_actions)]
    
    def transition(self, state: State, action: Action, rng: np.random.Generator) -> State:
        """§3: "s*_a obtained by using a from s"
        
        [ASSUMPTION] We model rank decrement on sound actions, 
        invalidity on some unsound actions.
        """
        action_idx = int(action.content.split("_")[1])
        is_sound = action_idx in self._sound_actions
        
        if is_sound:
            new_rank = max(0, state.rank - 1)
            new_valid = True
            new_terminal = new_rank == 0
        else:
            # Some unsound actions preserve validity but don't progress;
            # others break validity entirely
            if rng.random() < 0.5:
                new_rank = state.rank
                new_valid = True
                new_terminal = False
            else:
                new_rank = state.rank
                new_valid = False
                new_terminal = False
        
        return State(
            content=f"from_{state.content}_via_{action.content}",
            rank=new_rank,
            valid=new_valid,
            terminal=new_terminal,
        )
    
    def verifier(self, state: State, action: Action, rng: np.random.Generator) -> bool:
        """
        §4, Assumption 3: One-sided local verifier.
        
        In SWE-bench, visible tests provide a one-sided signal:
        passing visible tests does NOT guarantee hidden-test passing,
        but failing visible tests guarantees the patch is unsound.
        
        [UNSPECIFIED] We model this as: sound actions always pass verifier;
        unsound actions pass with probability (1 - ν).
        """
        action_idx = int(action.content.split("_")[1])
        is_sound = action_idx in self._sound_actions
        
        if is_sound:
            # §4, Assumption 3: "a ∈ Sound_x(s) implies V_x(s,a) = ACCEPT almost surely"
            return True
        else:
            # §4, Assumption 3: "a ∉ Sound_x(s) implies P[V_x(s,a) = REJECT] ≥ 1 - ν"
            nu = 0.3  # [UNSPECIFIED] Configurable noise parameter
            return rng.random() >= (1 - nu)
    
    def is_sound(self, state: State, action: Action) -> bool:
        """§3, Definition 2: ground-truth soundness check.
        
        [ASSUMPTION] This is the hidden verifier used for oracle baselines.
        The implemented system does NOT have access to this.
        """
        action_idx = int(action.content.split("_")[1])
        return action_idx in self._sound_actions
    
    def rank_bound(self) -> int:
        """§3, Definition 1: "rank bound L_x"""
        return self._rank_bound
