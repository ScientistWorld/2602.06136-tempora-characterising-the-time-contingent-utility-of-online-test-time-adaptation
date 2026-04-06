# Research Direction

## Research Problem
Test-time adaptation (TTA) methods improve pre-trained models on corrupted/unseen test data by adapting on-the-fly using only unlabelled target samples. The core question is: **how should we evaluate TTA methods for real-world deployments where latency matters?** Current evaluation ignores temporal overhead, ranking methods purely by offline accuracy — but in latency-sensitive deployments, a correct prediction arriving too late is useless.

## Core Contribution
Tempora introduces **three time-contingent utility metrics** that combine accuracy with temporal performance:
1. **Discrete utility** — for asynchronous streams with hard deadlines (availability × accuracy)
2. **Continuous utility** — for interactive settings with latency penalties (accuracy × hyperbolic decay)
3. **Amortised utility** — for budget-constrained deployments (adapted-phase + frozen-phase accuracy)

The paper's key finding is **rank instability**: offline rankings do NOT predict rankings under temporal pressure. ETA (offline SOTA at 48.4% accuracy) loses in 41.2% of 240 temporal evaluations and yields only 19.3% utility to the winner on average. Three failure modes cause this: availability collapse, accuracy erosion, and unproductive overhead.

## Approach Scope
The scientist should focus on **improving TTA evaluation or methods within the temporal constraint framework**. They may:
- Design new TTA methods that perform better under temporal pressure (e.g., corruption-conditioned compute allocation, time-aware scaling, anytime performance)
- Develop new temporal utility metrics or evaluation protocols
- Analyze why specific methods fail under specific temporal constraints
- Improve existing methods' efficiency/compute trade-offs

## Out of Bounds
- **Switching to a different evaluation paradigm** (e.g., ignoring temporal constraints entirely, evaluating only offline accuracy). The paper's thesis is that temporal constraints matter — evaluating without them sidesteps the contribution.
- **Using a fundamentally different backbone architecture**. The paper specifically uses ResNet-50 to enable direct comparison with prior work. Using ViT, EfficientNet, etc. would break comparability.
- **Using a different dataset** (CIFAR-C, ImageNet-100, etc.). The paper uses ImageNet-C at severity 5 for the same reason — enabling comparison with the extensive TTA literature that uses this benchmark.
- **Reporting only offline accuracy**. The scientist must evaluate under temporal constraints and report utility metrics, not just accuracy.

## Methodological Scope
Within the Tempora framework, the scientist has full freedom to:
- Improve any of the 7 TTA methods (AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR)
- Design new TTA methods optimized for specific temporal regimes
- Modify hyperparameters of existing methods
- Analyze method behavior under different corruptions or temporal pressures
- Propose new utility decompositions or evaluation protocols
