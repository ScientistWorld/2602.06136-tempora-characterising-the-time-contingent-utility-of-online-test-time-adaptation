# Experiments

This file describes the scientific purpose of each experiment in `scores.json`. A scientist agent can read this without knowing the paper's method.

## discrete_utility_100

Tests which TTA method provides the highest utility under the tightest temporal pressure (ρ=100%, meaning no idle time between batches). At this utilization, a method's latency directly determines what fraction of batches it can serve. Methods that are slow skip batches, reducing their availability. The metric captures both the accuracy of served batches and the fraction served.

## discrete_utility_70

Tests which TTA method wins under moderate temporal pressure (ρ=70%, meaning 30% idle time is available). Slower methods can now serve more batches, shifting the tradeoff toward accuracy.

## discrete_utility_50

Tests which TTA method wins under relaxed temporal pressure (ρ=50%, meaning 50% idle time is available).

## discrete_utility_35

Tests which TTA method wins under low temporal pressure (ρ=35%, meaning 65% idle time is available).

## discrete_utility_25

Tests which TTA method wins under minimal temporal pressure (ρ=25%, meaning 75% idle time is available).

## continuous_utility_T50

Tests which TTA method wins when the HCI threshold is very tight (T=50ms). The user values predictions highly only if they're fast; slow predictions are heavily penalized by the hyperbolic decay.

## continuous_utility_T100

Tests which TTA method wins when T=100ms (moderate HCI threshold).

## continuous_utility_T200

Tests which TTA method wins when T=200ms (relaxed HCI threshold).

## continuous_utility_T400

Tests which TTA method wins when T=400ms (very relaxed HCI threshold).

## continuous_utility_T1000

Tests which TTA method wins when T=1000ms (lenient HCI threshold).

## amortised_utility_B1

Tests which TTA method wins when only 1 second total adaptation budget is available. Methods that consume their budget quickly must freeze afterward and use the original model.

## amortised_utility_B2

Tests which TTA method wins with 2 seconds of adaptation budget.

## amortised_utility_B4

Tests which TTA method wins with 4 seconds of adaptation budget.

## amortised_utility_B8

Tests which TTA method wins with 8 seconds of adaptation budget.

## amortised_utility_B16

Tests which TTA method wins with 16 seconds of adaptation budget.

## amortised_utility_B32

Tests which TTA method wins with 32 seconds of adaptation budget.
