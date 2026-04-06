# Overview

- **Paper ID:** 2602.06136
- **Title:** Tempora: Characterising the Time-Contingent Utility of Online Test-Time Adaptation
- **Domain:** Computer Vision / Test-Time Adaptation / Evaluation Framework
- **TL;DR:** A framework for evaluating TTA methods under temporal constraints using three utility metrics that reveal rank instability — the offline best method (ETA) loses in 41.2% of evaluations under real-time pressure.

## Short Summary

Test-time adaptation (TTA) methods improve pre-trained models on corrupted test data by adapting on-the-fly using only unlabelled samples. Conventional evaluation ignores processing overhead, ranking methods purely by accuracy. Tempora introduces three time-contingent utility metrics that combine accuracy with temporal performance: **Discrete** (hard deadlines), **Continuous** (latency penalties), and **Amortised** (budget constraints). Evaluating 7 TTA methods across 240 temporal scenarios on ImageNet-C reveals rank instability — the offline best method loses in 41.2% of evaluations under temporal pressure, and no single method dominates across all temporal constraints.

## Key Results

- **Rank instability**: ETA (offline SOTA at 48.4% accuracy) wins only 58.8% of 240 temporal evaluations; it yields 19.3% utility to the winner on average and underperforms standard inference in 23.8% of evaluations
- **Discrete utility at ρ=100%**: AdaBN (31.7% accuracy, 97.2% availability) beats ETA (45.6% accuracy, 41.0% availability) — 30.8% vs 18.7% utility
- **Continuous utility at T=50ms**: AdaBN (89.6% responsiveness) yields 28.4% utility; ETA (15.0% responsiveness) yields only 7.2%
- **Amortised utility at B=1s**: SHOT-IM maintains 32.2% frozen accuracy (yields 32.2% utility); Tent/ETA/SAR collapse to 0.1% frozen accuracy
- **Three failure modes**: Availability collapse, accuracy erosion, and unproductive overhead — all from overhead not justified by accuracy gains
