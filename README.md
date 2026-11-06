# Tempora: Characterising the Time-Contingent Utility of Online Test-Time Adaptation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2602.06136"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2602.06136-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2602.06136](https://arxiv.org/abs/2602.06136) |
|:---|:---|
| **Domain** | Computer Vision / Test-Time Adaptation / Evaluation Framework |
| **TL;DR** | A framework for evaluating TTA methods under temporal constraints using three utility metrics that reveal rank instability — the offline best method (ETA) loses in 41.2% of evaluations under real-time pressure. |

## Summary

Test-time adaptation (TTA) methods improve pre-trained models on corrupted test data by adapting on-the-fly using only unlabelled samples. Conventional evaluation ignores processing overhead, ranking methods purely by accuracy. Tempora introduces three time-contingent utility metrics that combine accuracy with temporal performance: **Discrete** (hard deadlines), **Continuous** (latency penalties), and **Amortised** (budget constraints). Evaluating 7 TTA methods across 240 temporal scenarios on ImageNet-C reveals rank instability — the offline best method loses in 41.2% of evaluations under temporal pressure, and no single method dominates across all temporal constraints.

## Problem

Test-time adaptation (TTA) methods aim to improve a pre-trained model's accuracy on corrupted/unseen test data by adapting it on-the-fly using only unlabelled target samples. The key research question is: **when real-time constraints exist (latency deadlines, throughput budgets, or interactivity requirements), which TTA method delivers the best accuracy-time trade-off?** Conventional TTA evaluation ignores temporal overhead, ranking methods purely by offline accuracy — but in latency-sensitive deployments, a correct prediction arriving too late is useless.

## The paper's method

**Tempora** is a framework for evaluating test-time adaptation (TTA) methods under temporal constraints. It introduces three time-contingent utility metrics (Discrete, Continuous, Amortised) that combine accuracy with temporal performance, revealing that conventional offline TTA rankings are unstable under temporal pressure.

## Key results of the paper

- **Rank instability**: ETA (offline SOTA at 48.4% accuracy) wins only 58.8% of 240 temporal evaluations; it yields 19.3% utility to the winner on average and underperforms standard inference in 23.8% of evaluations
- **Discrete utility at ρ=100%**: AdaBN (31.7% accuracy, 97.2% availability) beats ETA (45.6% accuracy, 41.0% availability) — 30.8% vs 18.7% utility
- **Continuous utility at T=50ms**: AdaBN (89.6% responsiveness) yields 28.4% utility; ETA (15.0% responsiveness) yields only 7.2%
- **Amortised utility at B=1s**: SHOT-IM maintains 32.2% frozen accuracy (yields 32.2% utility); Tent/ETA/SAR collapse to 0.1% frozen accuracy
- **Three failure modes**: Availability collapse, accuracy erosion, and unproductive overhead — all from overhead not justified by accuracy gains

## Run it

```bash
pip install sciworld
sw research 2602.06136 --mode innovate --agent claude-code
sw evaluate 2602.06136
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

