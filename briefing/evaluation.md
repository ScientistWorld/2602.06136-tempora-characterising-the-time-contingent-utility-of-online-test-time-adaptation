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
