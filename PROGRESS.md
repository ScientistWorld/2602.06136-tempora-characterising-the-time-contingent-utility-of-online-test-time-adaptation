# Progress

## What Works
- Implemented Tempora evaluation framework with 3 time-contingent utility metrics
- Implemented all 7 TTA methods (Standard, AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR)
- Implemented on-the-fly corruption generator for ImageNet-C from ImageNet val images
- Implemented evaluation pipeline (eval/evaluate.py) with per-batch timing
- Filled briefing/ files (problem.md, evaluation.md, method.md, overview.md)
- Filled scoring/ files (reference.json, CONSTRAINTS.md, DIRECTION.md, TARGETS.md)
- Updated environment/ files (container.def, setup.sh)
- Updated all scripts (run.sh, evaluate.sh, reproduce.sh, download.sh, method.sh, baseline.sh)

## Results
No actual GPU results yet — evaluation is pending GPU job submission.

Expected (from paper's Table 9, 10, 11):
- Discrete ρ=100%: AdaBN (30.83%) > ETA (18.70%) — availability beats accuracy
- Continuous T=50ms: AdaBN (28.42%) > ETA (7.22%) — responsiveness penalty on gradient-based
- Amortised B=1s: SHOT-IM (32.22%) > AdaBN (31.72%) > Tent/ETA/SAR (<1%)
- Offline: ETA (48.35%) is clear winner

## Remaining
- Submit GPU job to run full evaluation on ImageNet-C with real timing measurements
- Collect reproduced numbers for at least discrete_utility (ρ=100%) and amortised_utility (B=1s)
- Fill scoring/scores.json with actual results
- Verify rank instability claim

## Issues
- System Python has broken packages (distutils-precedence.pth has null bytes, /usr/local full)
- Installed torch to /home/user/local/lib which is on GPFS (250TB) — works with PYTHONPATH
- GPU nodes need to be tested — torch may need different installation path on compute nodes

## Deviations from Paper
- ImageNet-C corruptions generated on-the-fly from ImageNet val images (no pre-downloaded ImageNet-C dataset)
- Using torchvision corruptions where available, PIL-based approximations for missing ones
- Scaled down sample count (8192 per corruption vs full 50K) for computational tractability within budget
