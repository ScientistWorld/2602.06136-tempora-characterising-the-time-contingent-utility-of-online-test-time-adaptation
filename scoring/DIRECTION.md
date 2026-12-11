# Research Direction

## Research problem

Online test-time adaptation (TTA) adapts a pre-trained model to a shifted test distribution
from unlabelled test batches. It is usually ranked by offline accuracy, as if time did not
matter. In deployments it does: answers have deadlines, users wait, and compute budgets run
out. The question is which adaptation strategies deliver the most *time-contingent utility*:
accuracy that arrives in time and persists within a compute budget.

## What the paper found (and the gym reproduces)

Gradient-based TTA gives the highest offline accuracy, but under strict temporal pressure its
overhead destroys utility: it serves ~41% of a saturated stream, its answers lose most of
their value to waiting, and after a 1 s overhead budget its frozen state collapses to chance.
A gradient-free method that only re-estimates normalisation statistics keeps almost all of
its (smaller) accuracy gain on time and wins overall.

## Open direction for a scientist

Get closer to the offline accuracy of the best adaptive methods while paying for it within the
temporal constraints: e.g. spend compute only when it pays, make adaptation cheaper or
amortised over the stream, make adapted state robust when updates stop, or anytime designs
whose gains do not depend on when adaptation halts (the paper's design requirements).
Any method family is in scope as long as it uses the given backbone and unlabelled batches.

## Out of bounds

- Changing the evaluator, the streams, the temporal parameters or the cost model.
- Other backbones or pretrained weights, labels, or any information about the test streams
  other than the batches themselves.
- Avoiding latency charges by doing work outside torch operators or by tampering with the
  evaluator.
