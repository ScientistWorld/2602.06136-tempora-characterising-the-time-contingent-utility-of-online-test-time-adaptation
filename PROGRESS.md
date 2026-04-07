# Progress

## What Works
- Implemented Tempora evaluation framework with 3 time-contingent utility metrics
- Implemented all 8 TTA methods (Standard, AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR)
- Implemented on-the-fly corruption generator for ImageNet-C from ImageNet val images
- Implemented evaluation pipeline (eval/evaluate.py) with per-batch timing
- Fixed torch installation: symlinked typing_extensions from uv cache to fix /usr/local corruption
- Updated setup.sh to install packages to /home/user/local (GPFS) with symlinks
- Updated all scripts (run.sh, evaluate.sh, reproduce.sh, download.sh)
- Filled briefing/ files (problem.md, evaluation.md, method.md, overview.md)
- Filled scoring/ files (reference.json, CONSTRAINTS.md, DIRECTION.md, TARGETS.md, EXPERIMENTS.md)

## Results
No GPU results yet — evaluation is running on GPU cluster.

Expected (from paper's Table 9, 10, 11):
- Discrete ρ=100%: AdaBN (30.83%) > ETA (18.70%) — availability beats accuracy
- Continuous T=50ms: AdaBN (28.42%) > ETA (7.22%) — responsiveness penalty on gradient-based
- Amortised B=1s: SHOT-IM (32.22%) > AdaBN (31.72%) > Tent/ETA/SAR (<1%)
- Offline: ETA (48.35%) is clear winner

Core claim: ETA wins offline but loses under temporal pressure due to high adaptation overhead.

## Remaining
- GPU job running: 8 methods × 15 corruptions × 8192 samples
- Collect reproduced numbers for discrete, continuous, amortised utility
- Fill scoring/scores.json with actual results
- Verify rank instability claim
- Update reference.json weights and coefficients from paper

## Issues
- System Python has broken packages (/usr/local FUSE 64MB full, typing_extensions corrupted)
- Fixed by: symlinking typing_extensions.py from uv cache to /usr/local/lib/python3.12/dist-packages/
- Login node has no GPU — cannot test torch CUDA directly
- Compute nodes: torch pre-installed in container overlay, should work

## Deviations from Paper
- ImageNet-C corruptions generated on-the-fly from ImageNet val images (no pre-downloaded ImageNet-C dataset)
- Using tensor-based corruptions (Gaussian noise, blur, etc.) for simplicity
- Scaled down sample count (8192 per corruption vs full 50K) for computational tractability
- LAME implementation uses explicit k-NN (may have different overhead than paper's optimized version)
