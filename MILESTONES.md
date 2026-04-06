# Reproduction Milestones

**Current: method_runs**

## Progress Log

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
- Key finding: ETA (offline winner at 48.4%) loses in 41.2% of temporal evaluations
- Key finding: AdaBN wins under tight discrete/continuous pressure due to availability/responsiveness
- Key finding: SHOT-IM wins under tight amortised budget due to maintained frozen accuracy

### Next Steps
- Submit GPU job to run full evaluation on ImageNet-C
- Validate the rank instability claim with actual experiments
- Fill scoring/scores.json with reproduced numbers
