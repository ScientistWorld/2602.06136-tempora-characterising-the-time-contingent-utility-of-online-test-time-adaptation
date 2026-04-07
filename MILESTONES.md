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

## Next Steps
- Wait for GPU job results
- Validate that rank instability claim holds (ETA offline > others, but AdaBN temporal > ETA)
- Fill scoring/scores.json with actual results
- Verify utility metrics match paper's patterns
