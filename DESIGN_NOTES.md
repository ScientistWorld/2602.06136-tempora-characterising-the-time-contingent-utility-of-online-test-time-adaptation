> **Superseded (2026-12-11):** this note describes the earlier artifact-averaging evaluator and the `results/` pipeline, both of which have been removed. The current design is described in `HARDENING.md` and `briefing/evaluation.md`.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script invokes `eval/test/evaluate.py`, writes `scoring/scores_test.json`, and carries a test-slice marker through the evaluator output.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py`. Both evaluators read method-produced raw artifacts from `results/*.json`; neither imports from `method/`, and neither reruns the paper method inline.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or match-the-paper metrics were found in the split evaluators or `scoring/reference.json`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts and validated `scoring/reference.json` as JSON.

## Changed

- Fixed a coverage mismatch: `scoring/reference.json` contains `amortised_utility_B1`, but the first train/test split only scored offline, discrete, and continuous utility. Added `amortised_utility_B1` to both `eval/train/evaluate.py` and `eval/test/evaluate.py` using the existing `amortised_B1` raw-artifact key.
- Kept the same experiment weights across the four experiments: `0.25` each. This preserves the paper's balance between offline accuracy, hard-deadline utility, interactive utility, and budgeted adaptation utility.
- Added required `description` fields to every nonzero metric entry in `scoring/reference.json`.
- Updated `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` defaults to `results/results_paper_latency.json`, matching the artifact produced by `scripts/run.sh`, while still allowing an explicit results file or `RESULTS_FILE` override.

## Runtime Concerns For Runner Iteration

- The split design depends on raw artifacts containing all 15 ImageNet-C corruption keys and the `amortised_B1` utility key for every scored method. The next runner should verify this with real artifacts.
- Train uses 8 corruptions and test uses 7 corruptions. This is a reasonable stratified held-out corruption split, but the test aggregate will have slightly higher variance because it averages one fewer corruption.
- The split evaluates temporal quantities derived from recorded latency-dependent utilities. This is central to the paper, but the next runner should confirm the raw artifacts were produced with the intended `LATENCY_MODE=paper` and `LATENCY_SCALE` settings so train/test scores are comparable.
