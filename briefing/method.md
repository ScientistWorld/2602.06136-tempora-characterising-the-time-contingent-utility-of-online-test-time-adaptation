# Paper's Method

How the paper approaches the problem — the Tempora framework.

## Key Contribution

**Tempora** is a framework for evaluating test-time adaptation (TTA) methods under temporal constraints. It introduces three time-contingent utility metrics (Discrete, Continuous, Amortised) that combine accuracy with temporal performance, revealing that conventional offline TTA rankings are unstable under temporal pressure.

## Approach

### Core Insight
Standard TTA evaluation ignores processing overhead. Methods with higher accuracy may have higher latency, making them worse under real-time constraints. The paper shows ETA (offline SOTA) loses in 41.2% of temporal evaluations and yields only 19.3% utility to the winner on average.

### Three Utility Metrics

**1. Discrete Utility** — for asynchronous streams with hard deadlines
- Models batches arriving at fixed intervals (e.g., sensor networks, monitoring)
- Slow methods skip batches: `U_discrete = α * a_served`
- Availability (α) = fraction of batches served; fast methods with modest accuracy beat slow methods with high accuracy

**2. Continuous Utility** — for interactive settings with latency penalties
- Models greedy user behavior: submit next batch upon receiving prediction
- Hyperbolic penalty decays prediction value: `κ_i = (1 + d_i/(T-λ))^-1`
- `U_continuous = (1/N) Σ a_i * κ_i` — every prediction served, but late ones lose value

**3. Amortised Utility** — for budget-constrained deployments
- Models total overhead budget: after budget exhausted, model freezes
- `U_amortised = β * a_adapt + (1-β) * a_frozen`
- Reveals whether adaptation gains persist after freezing (SHOT-IM maintains accuracy; Tent/ETA/SAR collapse)

### Failure Modes Identified
1. **Availability collapse**: Slow methods serve too few batches under discrete evaluation
2. **Accuracy erosion**: Gradient-based methods cause model drift, yielding near-0% frozen accuracy after budget exhaustion
3. **Unproductive overhead**: Budget consumed without lasting accuracy gains

### Design Requirements for Deployable TTA
1. Corruption-conditioned compute allocation
2. Time-aware scaling to meet deadlines
3. Anytime performance (gains regardless of when adaptation halts)

## Main Claims

- **Rank instability**: Offline rankings do NOT predict rankings under temporal pressure; ETA (offline winner) loses in 41.2% of temporal evaluations
- **Corruption-specific trade-offs**: Spearman correlation with offline ranking varies from r_s = -0.74 to r_s = +0.21 under T=50ms, depending on corruption type
- **Pressure-specific trade-offs**: No single method dominates across temporal pressure levels; SHOT-IM dominates at tight amortised budgets, ETA dominates when budgets relax
- **Three failure modes**: Availability collapse, accuracy erosion, unproductive overhead — all stem from overhead not justified by accuracy gains

## Reproduction in this gym

The evaluated methods are reproduced as `method/tta/` plugins following their original code:
Standard (frozen source model), AdaBN (batch-statistics normalisation with an EMA of the
target statistics), Tent (entropy minimisation of BN affine parameters, SGD lr 2.5e-4,
momentum 0.9, Nesterov) and ETA (EATA without the Fisher term: entropy filter 0.4 ln 1000,
redundancy filter 0.05, re-weighting, SGD lr 2.5e-4, momentum 0.9). Per App. B.3, methods that
modify BN track running statistics over the target domain (fresh buffers) for frozen inference.
The Tempora protocols (discrete rho = 100%, continuous T = 50 ms, amortised B = 1 s) and the
latency charging live in `eval/`; hidden-test results reproduce the paper's ordering and its
decomposition (AdaBN alpha 97.7% / kappa 0.894; Tent and ETA alpha 41.4% / kappa 0.155,
frozen accuracy 0.1% after ~17 adapted batches) on a scaled setup (7 held-out corruptions x
128 batches). LAME, NEO, SHOT-IM and SAR are not reproduced; their paper numbers are kept in
`scoring/reference.json` under `_paper_results`.
