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
Amortised utility captures whether a method can spend only a fixed adaptation budget and still serve the remaining stream from the frozen adapted state.

- **Metric**: `U_amortised = β * a_adapt + (1 - β) * a_frozen` (higher is better)
- **Target**: Under a 1 second budget, a deployable method should maintain useful frozen accuracy after adaptation stops
- **Key insight**: Some high-offline-accuracy gradient methods collapse under small overhead budgets, while cheaper or stable methods retain utility

## Constraint: offline_accuracy_floor
Methods must improve over standard inference on corrupted data.

- **Metric**: `mean_accuracy > 18.16%` (higher is better)
- **Constraint**: Under offline evaluation (no temporal pressure), at least one method should beat standard inference
- **Paper ranking**: ETA > SAR > Tent > SHOT-IM > AdaBN > NEO > Standard > LAME on all-corruption ImageNet-C severity 5

## Constraint: temporal_viability
Temporal utility must be reported alongside offline accuracy.

- **Metric**: discrete availability (`alpha`) and continuous responsiveness (`kappa`)
- **Metric**: amortised budget fraction (`beta`) and frozen accuracy after the budget cutoff
- **Constraint**: A method cannot be considered better solely by improving offline accuracy if its temporal utility drops under deployment pressure
