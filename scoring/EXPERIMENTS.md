# Experiments

This file describes the scientific purpose of each experiment in `scores.json`.
It is method-agnostic: future scientist agents should be able to improve any
method family and use the same evaluation artifacts.

## offline_accuracy

Measures classification accuracy on corrupted ImageNet validation images with
no deployment-time penalty. This establishes the usual offline ranking that
time-aware utility is compared against.

## discrete_utility_100

Measures accuracy under a hard real-time serving constraint with no idle time
between batches. The score combines the fraction of batches served before their
deadline with accuracy on served batches, so slow methods can lose utility even
when their offline accuracy is high.

## continuous_utility_T50

Measures interactive utility with a tight 50 ms response threshold. Predictions
are discounted continuously as latency exceeds the threshold, capturing the
trade-off between prediction quality and responsiveness.

## amortised_utility_B1

Measures deployment utility with a 1 second total adaptation budget. A method
receives adapted accuracy while budget remains and frozen-model accuracy after
the budget is exhausted.
