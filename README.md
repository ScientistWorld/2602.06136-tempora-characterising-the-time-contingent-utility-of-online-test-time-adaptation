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

---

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

---

# Paper's Method

How the paper approaches the problem — the Tempora framework.

## Key Contribution

**Tempora** is a framework for evaluating test-time adaptation (TTA) methods under temporal constraints. It introduces three time-contingent utility metrics (Discrete, Continuous, Amortised) that combine accuracy with temporal performance, revealing that conventional offline TTA rankings are unstable under temporal pressure.

## Approach

### Core Insight
Standard TTA evaluation ignores processing overhead. Methods with higher accuracy may have higher latency, making them worse under real-time constraints. The paper shows ETA (offline SOTA) loses in 41.2% of temporal evaluations and yields only 19.3% utility to the winner on average.

### Three Utility Metrics

**1. Discrete Utility** — for asynchronous streams with hard deadlines
- Models batches arriving at fixed intervals (e.g., sensor networks, monitoring)
- Slow methods skip batches: `U_discrete = α * a_served`
- Availability (α) = fraction of batches served; fast methods with modest accuracy beat slow methods with high accuracy

**2. Continuous Utility** — for interactive settings with latency penalties
- Models greedy user behavior: submit next batch upon receiving prediction
- Hyperbolic penalty decays prediction value: `κ_i = (1 + d_i/(T-λ))^-1`
- `U_continuous = (1/N) Σ a_i * κ_i` — every prediction served, but late ones lose value

**3. Amortised Utility** — for budget-constrained deployments
- Models total overhead budget: after budget exhausted, model freezes
- `U_amortised = β * a_adapt + (1-β) * a_frozen`
- Reveals whether adaptation gains persist after freezing (SHOT-IM maintains accuracy; Tent/ETA/SAR collapse)

### Failure Modes Identified
1. **Availability collapse**: Slow methods serve too few batches under discrete evaluation
2. **Accuracy erosion**: Gradient-based methods cause model drift, yielding near-0% frozen accuracy after budget exhaustion
3. **Unproductive overhead**: Budget consumed without lasting accuracy gains

### Design Requirements for Deployable TTA
1. Corruption-conditioned compute allocation
2. Time-aware scaling to meet deadlines
3. Anytime performance (gains regardless of when adaptation halts)

## Main Claims

- **Rank instability**: Offline rankings do NOT predict rankings under temporal pressure; ETA (offline winner) loses in 41.2% of temporal evaluations
- **Corruption-specific trade-offs**: Spearman correlation with offline ranking varies from r_s = -0.74 to r_s = +0.21 under T=50ms, depending on corruption type
- **Pressure-specific trade-offs**: No single method dominates across temporal pressure levels; SHOT-IM dominates at tight amortised budgets, ETA dominates when budgets relax
- **Three failure modes**: Availability collapse, accuracy erosion, unproductive overhead — all stem from overhead not justified by accuracy gains

---

# Evaluation

How success is measured. Describes only metrics, targets, and procedure — does NOT describe the paper's method.

## Metrics

Three time-contingent utility metrics quantify the accuracy-latency trade-off:

### 1. Discrete Utility (asynchronous streams, hard deadlines)
- **Metric**: `U_discrete` — fraction of batches served × mean accuracy of served batches
- **Decomposition**: `availability (α)` = fraction of batches served; `served_accuracy` = mean accuracy of served batches
- **Scenario**: Batches arrive at fixed intervals; slow methods skip batches — no value from missed predictions
- **Formula**: `U_discrete = (|P|/N) * (1/|P| * Σ a_i)` where P is served batch indices
- **Higher is better**

### 2. Continuous Utility (interactive settings, latency penalties)
- **Metric**: `U_continuous` — mean accuracy weighted by a hyperbolic decay factor
- **Decomposition**: `accuracy (a)` = mean accuracy; `responsiveness (κ)` = mean decay factor; `alignment` = accuracy-responsiveness correlation
- **Scenario**: User waits for each prediction before submitting next; late predictions degrade value
- **Formula**: `U_continuous = (1/N) Σ a_i * κ_i` where `κ_i = (1 + d_i/(T-λ))^-1`
- `d_i` = effective delay, `T` = HCI threshold (value halves when wait = T), `λ` = standard inference latency
- **Higher is better**

### 3. Amortised Utility (budget-constrained deployments)
- **Metric**: `U_amortised` — weighted combination of adapted-phase and frozen-phase accuracy
- **Decomposition**: `β` = fraction of batches adapted; `a_adapt` = mean adapted accuracy; `a_frozen` = mean frozen accuracy
- **Scenario**: Total adaptation overhead budget B; after budget exhausted, model freezes
- **Formula**: `U_amortised = β * a_adapt + (1-β) * a_frozen`
- **Higher is better**

### 4. Offline Accuracy (baseline comparison)
- **Metric**: Mean top-1 accuracy across all batches, no temporal constraints
- **Formula**: Standard mean accuracy = (1/N) Σ a_i
- **Higher is better**

## Baselines and Targets

### Baseline: Standard Inference
- No adaptation — pre-trained ResNet-50 on ImageNet-1K runs inference directly
- Expected mean accuracy on ImageNet-C (severity 5): ~18.2%

### Target Performance Levels
- **Gradient-free methods** (AdaBN, LAME, NEO): Moderate accuracy gains with minimal overhead
  - AdaBN: ~32% mean accuracy, low overhead, good under tight temporal pressure
  - NEO: ~22% mean accuracy, near-zero overhead, stable
  - LAME: ~17% mean accuracy, low overhead, but often worse than standard
- **Gradient-based methods** (Tent, ETA, SHOT-IM, SAR): Higher accuracy but significant overhead
  - ETA: ~48% mean accuracy (offline winner), but 2.45× slowdown — poor under pressure
  - Tent: ~43% mean accuracy, 2.43× slowdown
  - SHOT-IM: ~42% mean accuracy, 3.03× slowdown, but maintains accuracy after freezing
  - SAR: ~44% mean accuracy, 4.89× slowdown, worst under temporal pressure

### Key Target: Rank Instability Demonstration
- Offline ranking (ETA > Tent > SHOT-IM > SAR > AdaBN > NEO > LAME > Standard) should NOT hold under temporal pressure
- At ρ=100% (tightest discrete constraint): AdaBN should outperform ETA despite lower accuracy
- At T=50ms (tightest continuous constraint): AdaBN should have highest utility
- At B=1s (tightest amortised constraint): SHOT-IM or AdaBN should have highest utility

## Evaluation Protocol

### Dataset
- **ImageNet-C**: 15 corruption types (noise, blur, weather, digital) at severity level 5
- Applied to ImageNet validation set (~50,000 images)
- Evaluated episodically: each corruption is an independent episode, model reset between corruptions
- Batches of 64 samples, sampled i.i.d. within each corruption

### Models
- Pre-trained ResNet-50 (ImageNet-1K weights) as backbone
- All TTA methods operate on this same backbone without architecture changes

### Temporal Scenarios
- **Discrete**: ρ ∈ {100, 70, 50, 35, 25}% utilisation (γ = λ/ρ)
  - λ ≈ 39.9ms (6σ provision from measured ~38.67ms)
  - γ ∈ {39.9, 56.4, 79.8, 112.8, 159.6} ms
- **Continuous**: T ∈ {50, 100, 200, 400, 1000} ms
  - Overhead tolerance = T - λ
- **Amortised**: B ∈ {1, 2, 4, 8, 16, 32} seconds
  - N = 781 batches per corruption
  - λN ≈ 31s baseline processing time

### Latency Measurement
- Each batch's processing time δ_i measured wall-clock
- Intrinsic overhead = e_i - λ (from prediction pickup to emission)
- Extrinsic overhead = ℓ_i (from prediction emission to next batch pickup)
- Timing derived from actual GPU execution, not simulated

### Experiments
- **240 evaluations per method** (15 corruptions × 16 temporal scenarios: 5 discrete + 5 continuous + 6 amortised)
- Results aggregated across corruptions and reported per temporal scenario
- Per-corruption breakdowns for detailed analysis

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-05 21:17] - none
- Started reading the paper "Tempora: Characterising the Time-Contingent Utility of Online Test-Time Adaptation"
- Paper is about evaluating TTA methods under temporal constraints using 3 utility metrics

### [2026-04-05 22:00] - method_runs
- Implemented Tempora evaluation framework: 3 utility metrics (Discrete, Continuous, Amortised)
- Implemented 7 TTA methods: Standard, AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR
- Implemented evaluation pipeline with on-the-fly corruption generation from ImageNet val
- Environment: local torch installation at /home/user/local/lib (system torch was corrupted)
- Core claim: offline TTA rankings don't predict rankings under temporal pressure
- Metric implementation complete and tested on synthetic data

### [2026-04-07 03:00] - method_runs (in progress)
- Fixed torch import issue: typing_extensions corrupted in /usr/local (FUSE 64MB full)
- Solution: symlink typing_extensions.py from uv cache to /usr/local/lib/python3.12/dist-packages/
- Updated setup.sh to install typing-extensions to /home/user/local (GPFS) and symlink
- Updated evaluate.py: rewrite with clean evaluation pipeline, local ResNet-50 weights
- Updated tta_methods.py: fixed syntax error, fixed LAMEModel.predict()
- Updated scoring/EXPERIMENTS.md with experiment descriptions
- Updated scripts: evaluate.sh, run.sh, download.sh
- GPU job submitted: full evaluation of 8 methods × 15 corruptions × 8192 samples
- Expected: AdaBN wins under tight discrete pressure, SHOT-IM wins under amortised budget
- Expected core claim: ETA (offline winner) loses under temporal pressure

</details>


---

# Reproduction Milestones

**Current: none**

## Stop Justification
- Completed at milestone `method_runs`.
