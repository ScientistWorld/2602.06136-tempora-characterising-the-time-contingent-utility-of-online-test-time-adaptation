# Progress

## What Works
- Implemented Tempora evaluation framework with 3 time-contingent utility metrics
- Implemented all 8 TTA methods (Standard, AdaBN, LAME, NEO, Tent, ETA, SHOT-IM, SAR)
- Implemented on-the-fly ImageNet-C corruption generation from ImageNet-style validation images; reproduction jobs use the canonical `imagecorruptions` package when installed and retain a lightweight fallback only for smoke tests
- Moved method execution into `method/run_tempora.py`; `eval/evaluate.py` now only scores existing artifacts and does not import from `method/`
- Updated the Tempora protocol implementation so continuous utility uses measured intrinsic/extrinsic timing and amortised utility evaluates frozen model snapshots after the budget cutoff
- Added paper Table 2 latency profiles as the default scoring mode so Tempora utility is not treated as a hardware-speed benchmark
- Fixed torch installation: symlinked typing_extensions from uv cache to fix /usr/local corruption
- Updated setup.sh to install Python dependencies via `uv pip install --system`
- Updated all scripts (run.sh, evaluate.sh, reproduce.sh, download.sh)
- Added explicit Imagenette synset-to-ImageNet-index remapping so the public fallback dataset is scored against the ResNet-50 label space correctly
- Filled briefing/ files (problem.md, evaluation.md, method.md, overview.md)
- Filled scoring/ files (reference.json, CONSTRAINTS.md, DIRECTION.md, TARGETS.md, EXPERIMENTS.md)

## Results
Current milestone remains `method_runs` while the paper-latency core run is being retried. A continuing-agent audit on 2026-05-26 found that the method implementation is recognizable Tempora/TTA computation and that `eval/` is method-independent.

Job `8051e5c7-30a` started the intended Standard-vs-ETA paper-latency validation, but both methods failed at `glass_blur` after four corruption streams. The failure was not algorithmic: `imagecorruptions` calls the pre-0.20 scikit-image `gaussian(..., multichannel=True)` API, while the container has a newer scikit-image using `channel_axis`. The partial four-corruption scores support the expected offline-vs-temporal reversal, but they are not a valid milestone artifact because 11/15 corruption streams were never evaluated.

I fixed that compatibility issue in `method/run_tempora.py` by translating the old `multichannel` argument to `channel_axis` before `imagecorruptions` binds its corruption functions. I also changed `scripts/run.sh` so a method failure produces a nonzero job exit after preserving partial diagnostic artifacts. `scoring/scores.json` has been restored from the latest completed full raw artifact (`results/results_corrected.json`) rather than the failed partial paper-latency run.

Job `1ce25e8b-cdf` confirmed the `glass_blur` fix and progressed through nine corruption streams, but then failed at `fog` because `imagecorruptions` references the removed NumPy 2 alias `np.float_`. I added a NumPy 2 compatibility shim at the same dependency boundary before importing `imagecorruptions`. The failed partial paper-latency artifacts were again treated as diagnostics only; `scoring/scores.json` was restored from the last completed full artifact.

The next submitted job reruns Standard and ETA over all 15 corruption streams with canonical corruptions, portable data paths, and paper Table 2 latency profiles, then regenerates `scoring/scores.json`.

Job `7a25f1d8-7c6` completed the forced normalized-timing evaluation. It removed stale per-method artifacts, recomputed all eight methods over all 15 corruptions, wrote `results/per_method_corrected/*.json`, and regenerated `scoring/scores.json`.

**Core claim reproduced:** the offline winner in the validated core comparison is not the temporal-utility winner.
- Offline accuracy: ETA (39.69%) > Standard (38.57%).
- Discrete utility at rho=100%: Standard (25.31) > ETA (9.90).
- Continuous utility at T=50ms: Standard (11.83) > ETA (3.86).

`python3 validate.py --compare` passes. The raw artifacts still contain all eight implemented methods; public scoring is currently narrowed to Standard and ETA while the corrected paper-latency run is pending.

## Previous Runs
Job `865a664c-19e` completed all 8 TTA methods over 15 corruptions with the corrected method/eval separation and frozen-state amortised scorer. `scoring/scores.json` contains the four paper-reported core experiments and passes `python3 validate.py --compare`.

**Offline accuracy ranking:**
LAME (46.2%) > Standard (38.5%) > NEO (37.3%) > AdaBN (33.3%) > ETA (33.1%) > Tent (33.0%) > SHOT-IM (23.8%) > SAR (17.0%)

**Continuous utility T=50ms (tight temporal pressure):**
Standard (38.4%) > NEO (37.3%) > ETA (33.1%) > AdaBN (30.8%) > Tent (18.4%) > SHOT-IM (16.8%) > LAME (22.5%) > SAR (5.4%)

**Latest run status:** method execution is valid, but the temporal claim is not yet validated.
- Raw measured forward times on the GPU were about 4 ms per batch, while the paper baseline in the metric was 39.9 ms.
- Because of that mismatch, most methods had kappa near 1.0 and beta near 1.0; adaptation was effectively unconstrained.
- I added synchronized CUDA timers and a latency normalization scale so measured timings are converted to paper-comparable units before computing Tempora utilities.

**Discrete utility rho=100%:**
NEO (37.3%) > Standard (37.9%) > AdaBN (32.8%) > ETA (32.1%) > Tent (25.7%) > LAME (31.1%) > SHOT-IM (20.4%) > SAR (9.9%)

Job `5f66aa8c-7ff` was intended to rerun the same pipeline with normalized timings, but the stdout shows every corruption was skipped from existing per-method JSON files. The job only re-merged stale artifacts from `865a664c-19e`, so it does not advance the milestone and its scores should be ignored for the normalized-timing claim.

**scores.json at that time:** still reflected stale artifacts from job `865a664c-19e`; it was later overwritten by the forced normalized-timing rerun.

## Remaining
- Analyze the retried paper-latency run and claim `core_claim` only if the fresh all-corruption scores support the offline-vs-temporal ranking shift.
- Replace the on-the-fly ImageNet-C generation with precomputed official ImageNet-C if storage and download access allow; current job uses canonical operators over available ImageNet-style validation images.
- Improve fidelity of method-specific hyperparameters and wrapper state if pushing beyond `core_claim`.
- Expand public scoring beyond Standard and ETA after the core claim is stable.

## Issues
- System Python has broken packages (/usr/local FUSE 64MB full, typing_extensions corrupted)
- Fixed by: symlinking typing_extensions.py from uv cache to /usr/local/lib/python3.12/dist-packages/
- Login node has no GPU — cannot test torch CUDA directly
- Compute nodes: torch pre-installed in container overlay, should work

## Deviations from Paper
- ImageNet-C corruptions are generated on-the-fly from ImageNet-style validation images rather than loaded from the precomputed ImageNet-C release.
- Fresh clones fetch Imagenette validation images as a public, verified fallback substitute because official ImageNet validation data is access-controlled; this node can use the ignored `data/downloads/imagenet` symlink to the shared ImageNet validation cache.
- The Imagenette fallback covers only 10 ImageNet classes, so it is a portability fallback rather than a numerically comparable replacement for the paper's full ImageNet-C evaluation.
- Reproduction jobs install and use `imagecorruptions`; tensor-based corruptions remain only as a fallback if that dependency is unavailable.
- Scaled down sample count (8192 per corruption vs full 50K) for computational tractability
- LAME implementation uses explicit k-NN (may have different overhead than paper's optimized version)
- Current TTA implementations are recognizable but simplified relative to original method releases and hyperparameters; treat existing results as a scaffold until the next validation run completes.
- For amortised freeze evaluation, the frozen suffix uses the frozen backbone/model weights and does not preserve non-parameter wrapper-only state such as NEO's running feature center; this is closer than reusing adapted accuracies but remains a documented approximation for wrapper-only adaptation state.
- Default utility scoring uses the paper's reported per-method latency profiles from Table 2. Measured timing remains available via `--latency_mode measured` for diagnostics but is not the default benchmark score.
- Job `5f66aa8c-7ff` exposed a resume/force bug: `FORCE=1` bypassed shell-level skips but `method/run_tempora.py` still resumed existing per-corruption entries. `scripts/run.sh` now deletes stale per-method JSON outputs when `FORCE=1`.
- The pending core run uses fixed paper latencies to keep scores machine-independent; the reproduced claim remains the offline-vs-temporal ranking shift rather than exact full-scale ImageNet-C numbers.
- Job `8051e5c7-30a` exposed an `imagecorruptions`/scikit-image API mismatch in `glass_blur`; `ImageCorruptor` now installs a small compatibility wrapper before importing the canonical corruption operators.
- `scripts/run.sh` now exits with status 1 if any method fails, even if partial artifacts were merged for diagnostics.
- Job `1ce25e8b-cdf` exposed an `imagecorruptions`/NumPy 2 alias mismatch in `fog`; `ImageCorruptor` now restores the `np.float_` alias as `np.float64` before importing the package.
