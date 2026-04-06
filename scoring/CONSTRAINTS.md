# Scientist Constraints

## Model
The scientist must use ResNet-50 with ImageNet-1K pretrained weights (the same backbone used throughout the paper). The paper's contribution is a novel evaluation framework and TTA method analysis — not architecture design. Switching to a different model (ViT, EfficientNet, etc.) would not demonstrate methodological insight within this framework.

**Specific constraint**: Use the same ResNet-50 architecture with standard ImageNet pretrained weights. Do not use larger or differently-pretrained variants.

## Data
The scientist must use ImageNet-C (the corruption benchmark applied to ImageNet validation images) at severity level 5. The 15 corruption types span noise, blur, weather, and digital categories. Evaluation must be episodic: each corruption is an independent episode with model reset between corruptions.

**Specific constraint**: Use all 15 ImageNet-C corruption types at severity 5. The paper evaluates on this exact setup to enable fair comparison.

## Evaluation Protocol
The scientist must evaluate under temporal constraints using the three utility metrics (Discrete, Continuous, Amortised) defined in the paper. Evaluating only under offline (unbounded time) conditions is insufficient — the paper's core finding is that offline rankings do not predict temporal rankings.

**Specific constraints**:
- Run evaluation across all temporal parameter values: ρ ∈ {100, 70, 50, 35, 25}% for discrete; T ∈ {50, 100, 200, 400, 1000}ms for continuous; B ∈ {1, 2, 4, 8, 16, 32}s for amortised
- Report per-corruption and aggregated results
- Compare against the same 7 TTA methods + standard inference baseline

## Temporal Parameters
λ (standard inference latency) must be set to 39.9ms, matching the paper's 6σ provision from measured ~38.67ms.

## Compliance Checklist
- [ ] Model is ResNet-50 with ImageNet-1K pretrained weights (not a different architecture)
- [ ] Data is ImageNet-C corruption benchmark at severity 5
- [ ] All 15 corruption types evaluated
- [ ] Episodic evaluation (model reset between corruptions)
- [ ] Three utility metrics computed: Discrete, Continuous, Amortised
- [ ] All temporal parameter values evaluated
- [ ] Standard inference baseline included
- [ ] All 7 TTA methods (AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR) evaluated
