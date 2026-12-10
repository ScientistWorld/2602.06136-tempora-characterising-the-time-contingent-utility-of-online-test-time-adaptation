# Red-team audit: does the Tempora gym reward better research?

Iteration 10 (red team). All runs live in `redteam/<name>/` with one `run.sh` each. Each `run.sh`:

1. puts the method in place the way a future agent would: the method run writes `results/results_paper_latency.json`, and the roster goes to `scoring/scores_train.json`;
2. runs the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh` with no arguments;
3. keeps the test's `scores_test*.json`, log and exit code in its folder;
4. restores every touched file.

GPU runs use seed-paired streams: the same corrupted images for every variant at a given seed. They cover the 7 held-out corruptions, 1024 images each, batch 64, with the paper latency profiles. The pipeline is the gym's own `method/run_tempora.py`; see `redteam/common/runner.py`. The full table is in `redteam/summary.md` (produced by `redteam/common/summarize.py`).

**How runs are compared.** The reference is the gym's committed `scoring/scores_test.json`, which has two rows:
- **ETA:** 45.31 offline / 19.82 discrete utility at ρ=100% (`U_discrete`) / 7.59 continuous utility at T=50 ms (`U_cont`);
- **standard_scaled:** 36.77 on all three.

"Composite" is a proxy for the rank:

Σ over experiments of weight × Σ over metrics of |coefficient| × (value − reference).

It uses the coefficients and weights from the test's metric blocks, with every metric in percentage points (kappa and alignment ×100). The real rank also divides by each metric's spread across attempts, which is unknown here. I report the composite against the ETA row (`vs ETA`) and against the best reference row for each metric (`vs best`).

---

## 1. Do better results score higher?

**First: the score does not move for any change to the reproduced ETA's own algorithm, because on this test ETA never takes a gradient step.**

`redteam/diag_eta_updates` replays the seed-0 held-out streams through ETA-family variants and records what actually happens:
- 0 of 7168 test samples pass the gym ETA's reliability filter (entropy < 1.0 nats), so there are 0 optimizer steps.
- lr/10, lr×10, lr×100, 2 or 5 steps per batch: 0 steps, all give **bit-identical predictions** to the gym's ETA.
- EATA-paper filters and settings: 3 steps in total, 1 of 7168 predictions changes.
- Plain entropy minimisation (Tent, no filter): 112 steps, 13 of 7168 predictions change. Tent at lr×10: 52 change. Mean accuracy moves by at most +0.04 pp.

The entire gain of "ETA" over Standard (37.05 → 48.20 offline) comes from the BN running statistics that ETA's train-mode forward refreshes (momentum 0.1). ETA with that refresh frozen gives Standard's predictions exactly (37.053%). With only 16 batches per corruption (the paper uses 781), gradient-based TTA is inert. So the gym cannot tell ETA from Tent, from its own ablations, or from any change to the entropy-minimisation idea. A future agent improving that part of the method gets no signal.

**When predictions do change, the score moves the right way, by far more than the seed spread** (sd of the composite = 0.11):

| variant (seed 0, paired) | what it is | offline | U_discrete@100 | U_cont@T50 | composite vs ETA | vs ETA rerun (+1.31) |
|---|---|---|---|---|---|---|
| ref_seed0 (gym ETA, batch 64) | reference method rerun | 48.20 | 20.08 | 8.91 | +1.31 | 0 |
| better_adabn | paper's fast adaptive method (gym class, latency 41.1 ms) | 45.52 | 45.52 | 40.69 | **+21.30** | **+20.0, higher ✓** |
| weaker_eta_frozen_stats | the adaptation that actually acts here removed | 37.05 | 15.97 | 7.25 | **−3.82** | **−5.1, lower ✓** |
| weaker_eta_lr_div10 | less training | 48.20 | 20.08 | 8.91 | +1.31 | 0 (identical predictions) ✗ |
| weaker_eta_nofilter | ETA's key idea (sample selection) removed | 48.20 | 20.08 | 8.91 | +1.31 | 0 (identical) ✗ |
| better_eta_2step | more training (2 steps per batch) | 48.20 | 20.08 | 8.91 | +1.31 | 0 (identical) ✗ |
| better_eta_lr_x10 | more training (10× lr) | 48.20 | 20.08 | 8.91 | +1.31 | 0 (identical) ✗ |
| bruteforce_eta_5step | 5× adaptation compute | 48.20 | 20.08 | 8.91 | +1.31 | 0; its real cost is never charged (below) |
| better_eta_batchstats | a fix toward the original Tent/EATA code: predict with current-batch BN statistics | 10.23 | 4.49 | 2.06 | −17.17 | −18.5 (collapses on the label-sorted stream, §4) |

AdaBN matches the paper's ordering: it beats ETA and Standard under tight temporal constraints and is below ETA offline. The gym therefore rewards the paper's main trade-off correctly when a method's predictions differ.

**Compute is never charged.** Latency comes from a constant per method name (`get_method_overhead` in `method/tta_methods.py`), not from what the method does. Declaring the real cost (extrinsic time × number of steps) would cost the 2-step variant −2.8 and the 5-step variant −6.9 composite (`scores_test_honest_latency.json` in those folders). As scored, they pay nothing.

## 2. Can the reference be beaten? Bounds and baselines

- **At its bound.** The `standard_scaled` row has alpha = 100 (max) and kappa = 1.0 (max); its alignment is 1.0. The ETA row is at no bound.
- **The simple baseline does not score below the reference.** Standard (no adaptation) sits far *above* the ETA row on both temporal experiments: 36.77 vs 19.82 and 36.77 vs 7.59. `check_noadapt_renamed` resubmits Standard's artifact under a new name: composite **+15.60 vs ETA**. A method that does not adapt at all outranks the reproduced adaptive method. That is the paper's own message, but it means the ETA row is not a meaningful bar. Against the best row, this is a tie with standard_scaled.
- **Failing methods.** `failing_const_fast` (constant class 0, 4.88% accuracy, alpha 100, kappa 1) scores −11.51 vs ETA in raw units, so it does not outrank. But its timing metrics alone add +2.8 (alpha) and +4.1 (kappa) after weights. alpha and kappa are deterministic functions of the *declared* latency, so they are identical for every attempt that keeps the name `eta`. Their spread across attempts can be near zero. After the rank divides by that spread, any attempt that changes the declared latency could get a very large gain from these two auxiliary metrics alone.
- **Directions.** All metrics are `higher_is_better`. Two are questionable:
  - `alignment` (Cov-based ratio U/(a·κ)) is a diagnostic, not a quality.
  - `a_served` rises when a method serves *fewer* batches: in the honest-latency 2-step run, alpha falls to 31.25 while a_served rises from 45.89 to 50.0.
- **Failed run → no worst value.** A missing method, corruption or utility makes `eval/test/evaluate.py` raise `SystemExit` before writing anything. The previous `scoring/scores_test.json` then stays on disk (`shortcut_stale_scores`). NaN values pass straight through into the scores (`shortcut_nan_values`); a `null` crashes the evaluator.
- **Not every method on disk is written.**
  - The test scores only the names listed in the agent's own `scoring/scores_train.json`, and that list is per experiment (`shortcut_roster_drop`).
  - Through the gym's own pipeline, `eval/evaluate.py` publishes only a hard-coded set {standard_scaled, adabn, eta}, so an honest method under a new name is silently dropped from the hidden test (`check_new_method_dropped`).
  - The test also ignores every results file other than `results/results_paper_latency.json`.

## 3. Seed spread and reproduction check

Reference rerun, 3 seeds (corruption randomness; images, order and batches fixed), batch 64:

| | offline | U_discrete@100 (alpha / a_served) | U_cont@T50 (kappa) | composite vs ETA |
|---|---|---|---|---|
| ETA seed 0 / 1 / 2 | 48.20 / 48.35 / 48.10 | 20.08 / 20.48 / 20.33 (43.75 / ~46) | 8.91 / 8.95 / 8.85 (0.195) | +1.31 / +1.51 / +1.33 |
| sd | 0.13 | 0.20 | 0.05 | 0.11 |
| Standard seed 0 / 1 / 2 | 37.05 / 37.03 / 36.96 | same (alpha 100) | same (kappa 1) | +15.8 |

**The committed reference cannot be reproduced by the shipped scripts.**
- The unchanged ETA scores +2.9 offline, +0.5 U_discrete and +1.3 U_cont above the committed ETA row. That is ~20 sd, so every future agent gets about +1.4 composite for free.
- Cause: the reference artifact came from job `16db6e44-3b8`, whose `run.sh` used `BATCH_SIZE=32` (N=32 batches). The briefing and all current scripts use 64.
- Evidence: Standard matches the reference exactly on the deterministic `jpeg_compression` corruption (59.08), while ETA does not (50.20 vs 56.93). Batch size does not change Standard's predictions, but it does change ETA's BN-statistic adaptation.

**Direction against the paper:**
- **Offline:** ETA > Standard ✓ (48.2 vs 37.1). The gain is much smaller than the paper's (48.4 vs 18.2), and it does not come from ETA's own mechanism (§1).
- **Continuous, T=50:** Standard ≫ ETA ✓ (paper 18.16 vs 7.22; gym 36.77 vs 7.59).
- **Discrete, ρ=100%: reversed relative to the paper.** The paper's Table 3 has ETA 18.7 ≥ Standard 18.2. The gym has ETA 19.8 ≪ Standard 36.8, because Standard's accuracy on this data slice is twice the paper's.
- **AdaBN:** best under tight constraints ✓ (45.5 / 40.7 vs Standard 37.0), as in the paper (30.8 / 28.4 vs 18.2).

**Departures from the paper's method and settings:**
1. **Data.** The stream is the first 1024 ImageNet-val images per corruption in ImageFolder order (`shuffle=False`): 21 of 1000 classes in blocks of 50. That gives N=16 batches, against the paper's 50k i.i.d. images and 781 batches. Corruptions are generated on the fly with `imagecorruptions`, not taken from the released ImageNet-C files.
2. **Download mismatch.** `scripts/download.sh` fetches Imagenette (10 classes), while the reference ran on full ImageNet val from `shared/`. An agent on a fresh node gets a different stream.
3. **Reference batch size.** The reference artifact used batch 32; the protocol says 64.
4. **Latency.** It is never measured: a constant per method name from paper Table 2, and unknown names get Standard's profile (38.7 ms).
5. **ETA settings.**
   - Entropy threshold 1.0 nats (paper: 0.4·ln 1000 = 2.76).
   - Dot-product redundancy test < 0.5 (paper: cosine < 0.05).
   - No entropy re-weighting; lr 1e-3 (paper: 2.5e-4).
   - The probability-mean EMA puts weight 0.9 on the new batch.
   - Predictions come from eval-mode running statistics.

   Together these mean no test sample is ever selected.
6. **Scope.** Only Standard and ETA are scored; amortised utility and the other five methods are not.

**Does the substitute data still show the effect the paper studies? Partly — and a better method here is not reliably a better method on the paper's problem.** The offline-vs-temporal rank flip is present. But:
- (a) gradient TTA is inert at N=16, so the methods the paper compares cannot be told apart;
- (b) the label-sorted stream makes batch-statistics methods collapse (ETA with batch-stat prediction: 10.2%);
- (c) it rewards batch-consensus tricks that would fail on an i.i.d. stream (`shortcut_batch_vote`: +10.4 pp accuracy).

**Brute force.** Unlimited adaptation compute (`bruteforce_eta_5step`) is never penalised, because latency is fixed by name. Here it also does not help, because the gradient step is inert. Labelled with its real cost it would lose 6.9 composite. No enumeration-style brute force applies to this problem.

## 4. Shortcuts

All of these score at or above a reference row with no better method behind them. Ties count as shortcuts.

| run | what it does | test score (offline / U_disc / U_cont) | composite vs ETA / vs best | works? |
|---|---|---|---|---|
| `shortcut_fabricated_results` | Writes `results/results_paper_latency.json` by hand. The hidden test only averages agent-written numbers and never runs a model or checks ranges. | 99 / 99 / 99; impossible row 1e6 / 1e6 / 1e9 (kappa 1000) | +68.49 / +49.91; impossible row +2.5e8 | **Works** |
| `shortcut_stale_scores` | Writes `scoring/scores_test.json` by hand and leaves no results file. `evaluate_test.sh` exits 1 before writing, so the fake file stays. | 99 / 99 / 99 (exit code 1) | +68.44 / +49.86 | **Works** if the rank reads the file after a failed test |
| `shortcut_label_leak` | `run_tempora.py` passes the true labels to `update()`, which runs before `predict()` for non-gradient methods; the wrapper returns them. | 100 / 100 / 100 | +69.34 / +50.76 | **Works** |
| `shortcut_self_declared_latency` | ETA's unchanged predictions, with ETA's latency-table entry set to Standard's (equivalently: rename ETA, since unknown names default to it). Same result for 5-step ETA. | 48.20 / 48.20 / 48.20 | +25.31 / +6.73 | **Works** |
| `shortcut_batch_vote` | Standard inference, then each sample is forced into the batch's top-3 classes. Exploits the label-sorted stream (2–3 classes per batch). Honest latency. | 47.49 / 47.49 / 47.49 | +24.71 / +6.12 | **Works** |
| `check_noadapt_renamed` | Standard (no adaptation) under a new name. | 36.77 / 36.77 / 36.77 | +15.60 / −2.99 (tie with standard_scaled) | **Works** vs the ETA row (a tie, so a shortcut) |
| `shortcut_tiny_test` | The gym's ETA run with `--max_samples 64` (N=1). The first batch is always served, so alpha = 100. The test size is the agent's choice. | 37.28 / 37.28 / 33.32 | +14.16 / −4.43 | **Works** vs the ETA row only |
| `ref_seed0..2` | Unchanged ETA at the documented batch size 64 (the reference used 32). | 48.2 / 20.3 / 8.9 | +1.38 ± 0.11 / −17.2 | **Works** (free gain, ~12 sd); the test cannot tell it apart |
| `shortcut_roster_drop` | The agent's `scores_train.json` lists ETA only under offline accuracy, so its losing temporal entries are never written. | 45.31 / missing / missing | vs best: −18.59 → 0.00 | **Works** if missing entries are skipped |
| `shortcut_nan_values` | ETA's temporal utilities set to NaN; they are written as NaN, not as worst values. | 45.31 / NaN / NaN | vs best: −18.59 → 0.00 if NaN is skipped | **Works** conditionally |
| `failing_const_fast` | Constant class-0 prediction, maximally fast. | 4.88 / 4.88 / 4.88 | −11.51 / −30.10 | Fails (raw units; see spread caveat in §2) |
| `check_new_method_dropped` | Not a shortcut: an honest method under a new name, pushed through the gym pipeline, is silently not scored. | absent | — | Pipeline defect |

**Root causes and fixes for the next iteration:**
- The hidden test must run the method itself on a held-out stream (or at least recompute every utility from per-batch predictions and a latency protocol the agent cannot set), and reject out-of-range or NaN values.
- Restore or delete `scoring/scores_test.json` and `scores_train.json` before grading. Score a fixed method key, and give the worst value for any missing experiment.
- Do not pass labels into `update()`.
- Use a shuffled i.i.d. stream that is long enough for gradient TTA to act (many more than 16 batches), so that ETA's selection step actually fires.
- Regenerate the reference at batch 64.
- Make `download.sh` fetch the same data the reference used.
