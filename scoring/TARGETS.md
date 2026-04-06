# Evaluation Targets

## Primary: discrete_utility
Discrete utility captures accuracy-time trade-off for asynchronous streams with hard deadlines.

- **Metric**: `U_discrete = α * a_served` (higher is better)
- **Target**: A deployable TTA method should achieve U_discrete > 18.16% (standard inference baseline)
- **Key insight**: At ρ=100%, AdaBN (30.83%) beats ETA (18.70%) despite ETA's higher offline accuracy — availability matters

## Primary: continuous_utility
Continuous utility captures accuracy-time trade-off for interactive settings with latency penalties.

- **Metric**: `U_continuous = mean(a_i * κ_i)` where κ_i is hyperbolic decay factor (higher is better)
- **Target**: A deployable method should achieve U_continuous > 18.16%
- **Key insight**: At T=50ms, gradient-based methods (Tent/ETA/SHOT-IM/SAR) all have U_continuous below 10% due to responsiveness penalty

## Primary: amortised_utility
Amortised utility captures accuracy-time trade-off for budget-constrained deployments.

- **Metric**: `U_amortised = β * a_adapt + (1-β) * a_frozen` (higher is better)
- **Target**: A deployable method should achieve U_amortised > 18.16%
- **Key insight**: SHOT-IM (32.22%) maintains frozen accuracy; Tent/ETA/SAR collapse to <1% when budget exhausts

## Constraint: offline_accuracy_floor
Methods must improve over standard inference on corrupted data.

- **Metric**: `mean_accuracy > 18.16%` (higher is better)
- **Constraint**: Under offline evaluation (no temporal pressure), at least one method should beat standard inference

## Ablation: rank_instability
Offline rankings do NOT predict temporal rankings — this is the core finding.

- **Metric**: Spearman correlation r_s between offline and temporal rankings (lower |r_s| means more instability)
- **Target**: Under T=50ms, correlation varies from r_s=-0.74 (brightness) to r_s=+0.21 (Gaussian noise)
- **Constraint**: ETA wins offline but loses under temporal pressure in 41.2% of evaluations
