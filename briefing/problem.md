# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

Test-time adaptation (TTA) methods aim to improve a pre-trained model's accuracy on corrupted/unseen test data by adapting it on-the-fly using only unlabelled target samples. The key research question is: **when real-time constraints exist (latency deadlines, throughput budgets, or interactivity requirements), which TTA method delivers the best accuracy-time trade-off?** Conventional TTA evaluation ignores temporal overhead, ranking methods purely by offline accuracy — but in latency-sensitive deployments, a correct prediction arriving too late is useless.

## Why It Matters

Real-world ML deployments — autonomous vehicles, video surveillance, on-device classification — operate under strict temporal constraints. A method that achieves higher accuracy but introduces 200ms overhead may be worse than a simpler method with lower accuracy but minimal overhead, depending on the deployment context. Current evaluation methodology cannot distinguish which methods are practical for real-world deployment because it ignores the accuracy-latency trade-off.

## Success Criteria

A successful TTA method for time-constrained deployment should:
1. Maintain or improve accuracy over standard (non-adaptive) inference on corrupted data
2. Keep processing overhead low enough to meet deployment temporal constraints
3. Deliver meaningful accuracy gains that justify the temporal cost

The evaluation must compare methods not just by accuracy, but by **operational utility** — a metric that combines accuracy with temporal performance (availability, responsiveness, or budget efficiency).
