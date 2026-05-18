# REPRODUCTION_NOTES.md

## Ambiguity Audit for arXiv:2605.14163

This document classifies every implementation choice according to the paper2code citation-anchoring convention.

| Tag | Meaning | Action |
|-----|---------|--------|
| `§X.Y` | Directly specified in paper | Implement as stated |
| `§X.Y, Eq. N` | From equation N | Match equation exactly |
| `[UNSPECIFIED]` | Paper is silent | Use common default, list alternatives |
| `[PARTIALLY_SPECIFIED]` | Ambiguous/mentioned | Quote relevant passage, explain choice |
| `[ASSUMPTION]` | Inference from context | Document reasoning |
| `[FROM_OFFICIAL_CODE]` | From authors' code | Cite source |

---

## §3 — Verifier-Backed Committee Search

### Valid State System (`tasks.py`)

**`ValidStateSystem` class** — `§3, Definition 1`
- The paper defines a tuple: `(Sx, s0(x), Valid_x, Term_x, A(s), d_x(s))`
- `d_x(s)` is a rank function with `d_x(s) = 0` for terminal states
- `[UNSPECIFIED]` Exact data structure for states. We use a generic `State` dataclass with:
  - `content: str` (partial reasoning object)
  - `rank: int` (distance from solution)
  - `valid: bool` (whether a correct completion remains possible)
  - `terminal: bool` (verifier acceptance)
- `[UNSPECIFIED]` Action representation. We use `Action` dataclass with `content: str`.
- `[UNSPECIFIED]` State transition function `Φ_x(s, a)`. We implement as abstract method `transition(s, a) → State`.

### Committee Protocol Π_{k,m,r} (`protocol.py`)

**`CommitteeProtocol` class** — `§3, Committee Protocol definition`
1. **Propose (k):** `§3` — "samples k candidate actions from the proposer harness"
   - `[UNSPECIFIED]` Sampling distribution. We assume conditionally independent calls with identical success probability α.
2. **Critique (m):** `§3` — "applies m independent critic calls per candidate and discards candidates rejected at least once"
   - `[PARTIALLY_SPECIFIED]` The paper says "rejected at least once" but the theorem analysis (`§5, Theorem 2`) assumes critics reject independently with probability β. Our implementation matches the theorem: each candidate gets m independent critic votes, and is discarded if ANY critic rejects (conservative interpretation of "rejected at least once").
   - `[UNSPECIFIED]` How to handle the case where all candidates are rejected. The paper says "declares local failure." We raise `LocalFailureException`.
3. **Compare (r):** `§3` — "selects a Copeland winner among survivors using r comparator votes per pair"
   - `§5, Theorem 2` — "each of the r fresh comparator votes prefers a to b with probability at least 1/2 + σ"
   - `[UNSPECIFIED]` Tie-breaking rule. The theorem says "ties may be broken adversarially against a." We break ties randomly, which is slightly more favorable than adversarial.
   - `[UNSPECIFIED]` Copeland score calculation details. We implement standard Copeland: score = number of pairwise wins.
4. **Repeat L times:** `§3` — "applies it, and repeats"
   - `[UNSPECIFIED]` Maximum trajectory depth L. Set via config. The paper uses rank bound L_x implicitly.

---

## §4 — From Coverage to Reliable Local Steps

### Assumption 1: Per-State Local Coverage (`proposers.py`)

**`ProposerPortfolio` class** — `§4, Assumption 1`
- "For each problem size N, there exists a proposer portfolio P_N with |P_N| = poly(N)"
- "some proposer policy p_s ∈ P_N satisfies α(s, p_s) ≥ α_0 > 0"
- `[UNSPECIFIED]` Number of families G and portfolio size |P_N|. We make these configurable.
- `[UNSPECIFIED]` Round-robin assignment strategy. We implement uniform round-robin over the portfolio.
- `[ASSUMPTION]` The theorem uses "⌈k / |P_N|⌉ calls per policy" which implies deterministic round-robin. We implement this as `k // |P_N|` calls per policy with remainder distributed.

### Assumption 2: Efficient Local Identifiability (`critics.py`)

**`Critic` and `Comparator` classes** — `§4, Assumption 2`
- (i) `a ∈ Sound_x(s) ⇒ Crit_s(a) never emits verified rejection` — one-sidedness
- (ii) `a ∉ Sound_x(s) ⇒ P[Crit_s(a) = REJECT] ≥ β_0`
- (iii) `a ∈ Sound, b ∉ Sound ⇒ P[Comp_s(a,b) = a] ≥ 1/2 + σ_0`
- `[UNSPECIFIED]` Concrete critic/comparator implementations. The paper discusses verifiers, proof checkers, type checkers, etc. but provides no learned critic architecture. We provide:
  - `OracleCritic` (perfect, for oracle baselines)
  - `NoisyCritic` (Bernoulli rejection with configurable β)
  - `NoisyComparator` (Bradley-Terry model with configurable σ)

### Assumption 3: One-Sided Local Verifier (`critics.py`)

**`VerifierCritic` class** — `§4, Assumption 3`
- `a ∈ Sound ⇒ V_x(s,a) = ACCEPT` almost surely
- `a ∉ Sound ⇒ P[V_x(s,a) = REJECT] ≥ 1 - ν`
- `[UNSPECIFIED]` The paper does not specify ν values. We make ν configurable.
- `[ASSUMPTION]` Corollary 1 derives β_0 = 1 - ν and σ_0 = (1 - ν)/2. We implement these exact formulas.

### Proposition 1: Coverage ≠ Identifiability (`protocol.py`)

**`CoverageNoIdentifiabilityDemo` class** — `§4, Proposition 1`
- The proposition constructs a one-step task with M actions, hidden parameter θ, and Uniform(A) proposer.
- `[UNSPECIFIED]` M value. We use M=10 as a demo.
- `[UNSPECIFIED]` Exact proof construction. We implement the explicit construction from the proof: Sound_θ = A \\ {θ}, proposer is uniform.

---

## §5 — Amplification Along a Trajectory

### Theorem 2: Local Error Decomposition (`bounds.py`)

**`local_error_bound(k, m, r, alpha, beta, sigma)`** — `§5, Theorem 2`
- `ε_loc(s) ≤ ε_prop(k;s) + k²(1-β)^m e^(-2rσ²)` — exact bound
- `ε_loc(s) ≤ ε_prop(k;s) + k² e^(-βm - 2rσ²)` — simplified using 1-β ≤ e^(-β)
- `[PARTIALLY_SPECIFIED]` "conditional independence assumptions stated in Appendix E" — We assume:
  - Proposer calls are conditionally independent given state
  - Critic calls are independent across candidates and within a candidate
  - Comparator votes are fresh relative to critic randomness
  - All randomness is independent of the latent state parameters

### Lemma 1: Adaptive Cumulative-Error Bound (`bounds.py`)

**`global_error_bound(L, epsilon)`** — `§5, Lemma 1`
- `err_x(k,m,r) ≤ Σ_{t=0}^{L_x-1} E[ε_t]` — exact bound
- `err_x(k,m,r) ≤ L_x · ε` if ε_t ≤ ε for all t
- `[UNSPECIFIED]` The paper assumes "rank bound L_x" but does not specify how to compute L_x for concrete tasks. We make it a task property.

### Sizing Rule (`bounds.py`)

**`sizing_rule(L, delta, alpha, beta, sigma)`** — `§5, Sizing rule`
- The paper states: if `ε_prop(k) + k²e^(-βm - 2rσ²) ≤ δ/L`, then global failure ≤ δ.
- `[UNSPECIFIED]` The paper does not provide an explicit algorithm to solve for (k,m,r) given a budget. We implement a greedy search: maximize success probability subject to a token/call budget constraint.

---

## §6 — Blind-Spot Ceilings and Boostable Capability

### Lemma 2: Local Oracle Miss and Blind-Spot Floor (`bounds.py`)

**`blind_spot_decomposition(k, q_distribution)`** — `§6, Lemma 2`
- `ε_prop(k;s) = E[(1 - q_s(Z))^k]` — exact formula
- `B_s = P(q_s(Z) = 0)` — blind-spot mass
- `R_k(s) = E[(1 - q_s(Z))^k · 1{q_s(Z) > 0}]` — finite-sampling residual
- `[UNSPECIFIED]` Distribution of q_s(Z). We implement:
  - `PointMassQ` (deterministic q)
  - `BetaQ` (Beta-distributed q, conjugate for Bernoulli)
  - `CommonShockQ` (`§F.5` special case: shared fate with probability ρ)

### Proposition 2: Heterogeneous Portfolio Oracle Miss (`bounds.py`)

**`heterogeneous_blind_spot({n_g}, {q_g})`** — `§6/Appendix F, Proposition 2`
- `ε_prop({n_g}; s) = E[∏_g (1 - q_g(Z))^{n_g}]`
- `[UNSPECIFIED]` Number of families G and allocation {n_g}. Configurable.

### Proposition 3: Lower-Tail Bound (`bounds.py`)

**`lower_tail_bound(k, a, C)`** — `§6/Appendix F, Proposition 3`
- If `P(0 < q_s(Z) ≤ t) ≤ C t^a`, then `R_k(s) ≤ C(a log k / k)^a + k^{-a}`
- `[UNSPECIFIED]` Values of a and C for real LLMs. We make these configurable and provide examples.

### Terminal-Output Oracle Curves (`evaluate.py`)

**`oracle_best_of_k(k, q_dist)`** — `§6/Appendix F, Task-level oracle curves`
- `p_oracle(k; P) = 1 - E[(1 - q_P(Z))^k]`
- `[UNSPECIFIED]` The paper does not specify how q_P(Z) relates to the local q_s(Z). We implement the terminal-output version directly as a task property.

---

## Empirical Section (SWE-bench)

### Task Setup (`tasks.py`)

- `[UNSPECIFIED]` The paper evaluates on SWE-bench Verified but does not release their exact harness, prompts, or agent implementation. We do NOT reproduce the empirical section because:
  - No access to GPT-5.4 nano API
  - No SWE-bench Verified dataset included
  - No author-provided code to port
  - The agent orchestration details (reviewer prompts, comparator prompts, tool calls) are not specified
- `[ASSUMPTION]` We provide a `SyntheticSWEBench` simulator that captures the structural properties:
  - Task instances with visible tests and hidden tests
  - Patch proposals as actions
  - Verifier that checks visible tests (one-sided, imperfect)
  - Oracle verifier that checks hidden tests (ground truth)

### Figure 1 Replication (`notebooks/walkthrough.ipynb`)

- `[UNSPECIFIED]` Exact data points for Figure 1 curves. We generate synthetic curves matching the reported numbers:
  - Nano baseline: 67.0%
  - Nano orchestration k=8: 76.4%
  - Oracle best-of-8: 79.0%
  - Reference model performances: Gemini 3 Pro 76.4%, Claude Opus 4.5 Thinking 76.4%, GPT-5.4 mini 73.0%, GPT-5.4 78.2%, Claude Opus 4.7 82.0%, GPT-5.5 82.6%
- `[ASSUMPTION]` The paper does not specify the functional form of the diversity curves. We fit exponential approach to oracle ceiling.

---

## Global Design Decisions

1. **Language:** Python 3.9+ (paper uses theoretical notation, no code provided)
2. **No external LLM calls:** The paper analyzes black-box LLMs but provides no API. Our implementation is simulation-based.
3. **Random seeding:** All stochastic components accept `np.random.Generator` for reproducibility.
4. **Type hints:** Full typing for all public APIs.
5. **Testing:** Unit tests verify each theorem's inequality holds under simulated conditions.
