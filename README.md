# paper-2605.14163: Agentic Systems as Boosting Weak Reasoning Models

**Paper:** [arXiv:2605.14163v1](https://arxiv.org/abs/2605.14163)  
**Authors:** Varun Sunkaraneni, Pierfrancesco Beneventano, Riccardo Neumarker, Tomaso Poggio, Tomer Galanti  
**Published:** 2026-05-13

## Paper Summary

This paper formalizes verifier-backed committee search as **inference-time boosting** for reasoning language models. The central claim: a committee of weak reasoning-model calls can reach the performance of much stronger models — but only when two distinct resources are present:

1. **Proposal Coverage** — good moves appear in the sample pool
2. **Local Identifiability** — the system can recognize them (via tests, execution, proof checkers, etc.)

The key empirical result: GPT-5.4 nano solves 67.0% of SWE-bench Verified tasks in one shot, but with a critic–comparator orchestration using k=8 proposals, reaches **76.4%** — matching Gemini 3 Pro and Claude Opus 4.5 Thinking. The oracle best-of-8 upper bound is 79.0%, showing that correct patches are often already latent in weak model pools.

## Repository Structure

```
paper-2605.14163/
├── README.md                    # This file
├── REPRODUCTION_NOTES.md        # Ambiguity audit and design decisions
├── requirements.txt             # Pinned dependencies
├── src/
│   ├── protocol.py              # §3 — Committee protocol Π_{k,m,r}
│   ├── bounds.py                # §4-5 — Theoretical bound calculations
│   ├── tasks.py                 # §3 — Valid state system definitions
│   ├── proposers.py             # §4 — Proposer portfolio and coverage
│   ├── critics.py               # §4 — Critic and comparator implementations
│   ├── evaluate.py              # §6 — Oracle curves and recovery metrics
│   └── simulation.py            # End-to-end simulation runner
├── configs/
│   └── base.yaml                # Hyperparameters and budget settings
└── notebooks/
    └── walkthrough.ipynb        # Pedagogical: paper → code → checks
```

## Quick Start

```bash
pip install -r requirements.txt
python -m src.simulation --config configs/base.yaml
```

## Citation

```bibtex
@article{Sunkaraneni2026_260514163,
  title = {Agentic Systems as Boosting Weak Reasoning Models},
  author = {Sunkaraneni, Varun and Beneventano, Pierfrancesco and Neumarker, Riccardo and Poggio, Tomaso and Galanti, Tomer},
  year = {2026},
  eprint = {2605.14163},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2605.14163}
}
```
