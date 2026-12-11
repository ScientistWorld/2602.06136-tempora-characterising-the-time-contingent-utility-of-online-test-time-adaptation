# Evaluation Targets

Scores are produced by `scripts/evaluate_train.sh` (visible slice, `scoring/scores_train.json`;
`scripts/evaluate.sh` writes the same slice to `scoring/scores.json`) and by
`scripts/evaluate_test.sh` (hidden slice, no arguments, `scoring/scores_test.json`). Every
method file in `method/tta/` is run and scored in all four experiments; a method that fails,
violates a guard or returns malformed output gets 0 (the worst value) in every metric.

Ranking: sum over experiments of weight (0.25 each) x coefficient (1.0 for each primary
metric, 0 for diagnostics) x improvement, with direction from `higher_is_better`. All primaries
are percentages, so the composite equals the mean of the four primary metrics.

## Reference values (hidden test, `scoring/reference.json`)

| method | offline acc | U_discrete (rho=100%) | U_continuous (T=50 ms) | U_amortised (B=1 s) | composite |
|---|---|---|---|---|---|
| standard (no adaptation) | 16.60 | 16.60 | 16.60 | 16.60 | 16.60 |
| AdaBN | 30.43 | 29.69 | 27.20 | 30.43 | **29.44** |
| Tent | 35.38 | 13.44 | 5.51 | 4.18 | 14.63 |
| ETA | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 |

The reference to beat is AdaBN (best composite). ETA is the best offline method; under the
temporal protocols its overhead makes it no better than standard inference overall.

## Primary targets (benefit)

- `discrete_utility_100.U_discrete` — keep up with a saturated hard-deadline stream while being accurate.
- `continuous_utility_T50.U_continuous` — accurate answers without making an interactive user wait.
- `amortised_utility_B1.U_amortised` — gains that persist after a 1 s overhead budget is spent.

## Constraint target

- `offline_accuracy.mean_accuracy` — the accuracy side of the trade-off. It is scored with the
  same weight so that a method cannot "win" the time-contingent experiments by simply not
  adapting (standard inference has perfect timeliness but 16.6% accuracy): adaptation has to
  deliver accuracy, and the temporal experiments make sure it is delivered on time.
- Latency is not a self-reported number: it is charged by the evaluator from executed compute
  (calibrated to 38.7 ms for a standard ResNet-50 forward at batch 64), so faster-looking
  methods must actually do less work.

## Diagnostics (coefficient 0)

`alpha`, `a_served` (discrete); `a`, `kappa` (continuous); `beta`, `a_adapt`, `a_frozen`
(amortised). Paper counterparts: AdaBN alpha 97.2%, kappa 0.896; Tent/ETA alpha ~41%,
kappa ~0.15, frozen accuracy ~0.1% (gym: 97.7%, 0.894; 41.4%, 0.155, 0.10%).
