# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-26 19:20] - method_runs
- Audited the existing Tempora implementation against the paper's formulas and result tables.
- Added portable data/model paths, a self-contained download script, canonical `imagecorruptions` operators when installed, and paper Table 2 latency profiles for machine-independent utility scoring.
- Kept the milestone at `method_runs` pending a fresh compute-node job over Standard and ETA.

### [2026-05-26 19:24] - method_runs
- Continuing-agent audit found the implementation is a real Tempora-style TTA evaluation rather than a surrogate: method wrappers run online updates, and `eval/` only aggregates method artifacts.
- Regenerated `scoring/scores.json` from the latest completed raw artifact with the current evaluator, restoring the four declared scoring experiments.
- Did not restore `core_claim` yet because no completed artifact exists from the corrected paper-latency run; resubmitting that job.

### [2026-05-26 19:37] - method_runs
- Reviewed job `8051e5c7-30a`: both Standard and ETA failed on `glass_blur` because `imagecorruptions` used the old scikit-image `multichannel` Gaussian API.
- Patched the canonical corruption loader for scikit-image compatibility and made `scripts/run.sh` fail nonzero when any method fails.
- Kept the milestone at `method_runs`; resubmitting the all-corruption paper-latency core validation.

### [2026-05-26 19:53] - method_runs
- Reviewed job `1ce25e8b-cdf`: the scikit-image patch worked, and both methods advanced through `glass_blur`, but `fog` failed on the removed NumPy 2 `np.float_` alias.
- Added a NumPy 2 compatibility shim before importing `imagecorruptions` and restored `scoring/scores.json` from the latest completed full artifact.
- Kept the milestone at `method_runs`; resubmitting the all-corruption paper-latency core validation.

### [2026-05-26 20:14] - core_claim
- Reviewed job `372b6a1c-b71`: Standard and ETA completed all 15 corruption streams with paper latency profiles.
- Reproduced the central Tempora claim: ETA improves offline accuracy over Standard, but Standard wins under discrete and continuous time-contingent utility.
- Submitting a 1024-sample expansion run to make the B=1s amortised budget constraint nontrivial.

## Stop Justification
- Not stopped. A core-claim expansion job is being submitted.
