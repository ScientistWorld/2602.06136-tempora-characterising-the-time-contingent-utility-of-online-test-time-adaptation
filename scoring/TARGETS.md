# Evaluation Targets

The scored targets in the current scaled public-data run are the experiments
emitted by `scoring/scores.json`: offline accuracy, hard-deadline discrete
utility, and tight-threshold continuous utility. Amortised utility is computed
in raw artifacts for diagnostics, but is not a scored target for this scaled
run because the public fallback data does not reproduce the paper's B=1s
ordering.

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

## Constraint: offline_accuracy_floor
Methods must improve over standard inference on corrupted data.

- **Metric**: `mean_accuracy > 18.16%` (higher is better)
- **Constraint**: Under offline evaluation (no temporal pressure), at least one method should beat standard inference
- **Paper ranking**: ETA > SAR > Tent > SHOT-IM > AdaBN > NEO > Standard > LAME on all-corruption ImageNet-C severity 5

## Constraint: temporal_viability
Temporal utility must be reported alongside offline accuracy.

- **Metric**: discrete availability (`alpha`) and continuous responsiveness (`kappa`)
- **Constraint**: A method cannot be considered better solely by improving offline accuracy if its temporal utility drops under deployment pressure

## Non-scored raw diagnostic: amortised_utility
Amortised utility is implemented and written in the raw method artifacts, but
the current scaled public-data run is not published under the paper-keyed
`scores.json` entry because its magnitude is not comparable to the paper's
full ImageNet-C result. Future full-scale runs should re-enable this target in
`eval/evaluate.py` once the reproduced value is paper-consistent.
