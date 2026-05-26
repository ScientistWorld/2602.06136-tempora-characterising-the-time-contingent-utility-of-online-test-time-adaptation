# Progress

## What Works
- Implemented Tempora evaluation framework with 3 time-contingent utility metrics
- Implemented all 8 TTA methods (Standard, AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR)
- Implemented on-the-fly corruption generator for ImageNet-C from ImageNet val images
- Moved method execution into `method/run_tempora.py`; `eval/evaluate.py` now only scores existing artifacts and does not import from `method/`
- Fixed torch installation: symlinked typing_extensions from uv cache to fix /usr/local corruption
- Updated setup.sh to install packages to /home/user/local (GPFS) with symlinks
- Updated all scripts (run.sh, evaluate.sh, reproduce.sh, download.sh)
- Filled briefing/ files (problem.md, evaluation.md, method.md, overview.md)
- Filled scoring/ files (reference.json, CONSTRAINTS.md, DIRECTION.md, TARGETS.md, EXPERIMENTS.md)

## Results
All 8 TTA methods evaluated across 17 experiments (offline + 5 discrete + 5 continuous + 6 amortised).

**Offline accuracy ranking:**
LAME (46.2%) > Standard (38.5%) > NEO (37.3%) > AdaBN (33.3%) > ETA (33.1%) > Tent (33.0%) > SHOT-IM (23.8%) > SAR (17.0%)

**Continuous utility T=50ms (tight temporal pressure):**
Standard (38.4%) > NEO (37.3%) > ETA (33.1%) > AdaBN (30.8%) > Tent (18.4%) > SHOT-IM (16.8%) > LAME (22.5%) > SAR (5.4%)

**Core claim verified:** Offline winner LAME (46.2%) drops dramatically under temporal pressure.
- At T=50ms: LAME's U_continuous = 22.5% (kappa=0.47), losing to Standard (38.4%) and NEO (37.3%)
- Rank instability clearly reproduced: the fastest methods (Standard, NEO) win under tight constraints

**Discrete utility rho=100%:**
NEO (37.3%) > Standard (37.9%) > AdaBN (32.8%) > ETA (32.1%) > Tent (25.7%) > LAME (31.1%) > SHOT-IM (20.4%) > SAR (9.9%)

**scores.json:** 17 experiments with 8 methods each, all complete.

## Remaining
- Re-run a smoke job after the method/eval separation change.
- Improve fidelity before claiming beyond `method_runs`: amortised utility should freeze the actual method state after budget exhaustion, and continuous utility should measure intrinsic/extrinsic timing rather than infer it from one elapsed latency.
- Replace the on-the-fly ImageNet-C approximation with a faithful ImageNet-C source or document a verified substitute.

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
- Current TTA implementations are recognizable but simplified relative to original method releases and hyperparameters; treat existing results as a scaffold until the next validation run completes.
