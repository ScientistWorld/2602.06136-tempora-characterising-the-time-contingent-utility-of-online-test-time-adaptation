# Problem Definition

This file defines the benchmark problem without assuming any particular adaptation algorithm.

## Research Question

Test-time adaptation (TTA) aims to improve a pre-trained classifier on shifted test data
(here: severely corrupted ImageNet images) using only the unlabelled test batches as they
arrive. Conventional evaluation ranks methods by offline accuracy, as if the stream waited for
every adaptation step. The question here is: **when time matters — hard deadlines, waiting
users, or a limited compute allowance — which strategy delivers the most useful accuracy?**

## Why It Matters

Deployed models serve streams in real time. Extra computation delays answers, makes a pipeline
skip inputs, or exhausts a budget; an accurate answer that arrives too late, or a gain that
vanishes once extra computation stops, has little value. A method that is best offline can be
worse than doing nothing once its overhead is accounted for.

## Success Criteria

A successful method, given a fixed pre-trained ResNet-50 and unlabelled corrupted batches:
1. improves accuracy over standard (non-adaptive) inference;
2. keeps its overhead small enough that the improvement survives hard deadlines (discrete
   utility), waiting-time penalties (continuous utility) and a fixed overhead budget
   (amortised utility);
3. does so on corruption types it has not been tuned on (the hidden test uses other
   corruptions and other images than the visible slice).

Success is measured by the four experiments in `briefing/evaluation.md`; latency is charged by
the evaluator from the computation a method actually performs.
