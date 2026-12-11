# Hardening report (final iteration)

This iteration rebuilt the hidden test so that it **runs every method itself** and charges each
method for the compute it actually performs. The red-team audit (`REDTEAM.md`) found that the old
test only averaged numbers that the agent's own pipeline had written, and that latency was a
constant looked up by method name. Every shortcut in that report followed from those two facts,
so I fixed both and did not patch shortcuts one at a time. I then checked the new test in two GPU
jobs, using the reference methods, better and weaker variants, a brute-force variant and 22
shortcut probes. A third, short job checks that a method can still beat the reference.

All numbers below come from the hidden test (7 held-out corruptions × 128 batches × 64 images)
unless marked *train*. "Composite" is the rank proxy: Σ weight × coefficient × primary metric
over the four scored experiments. That is the mean of offline accuracy, `U_discrete` (ρ=100%),
`U_continuous` (T=50 ms) and `U_amortised` (B=1 s), each in percent. "Paired t" is a t-test
across the 7 corruption streams on the per-stream composite difference (df=6; batches within a
stream are not independent for adaptive methods, so the stream is the unit).

Raw outputs:
- `redteam/hardening_audit/out/`: job 2, the final evaluator. `summary.md`, `scores_*_all.json`, raw per-batch contributions, logs.
- `redteam/hardening_audit/out_job1_v2weights_64b/`: job 1.
- `redteam/hardening_audit/out_job3/`: job 3.

The probe and variant sources are in `redteam/hardening_audit/methods*/`, and the job driver is `redteam/hardening_audit/run_audit.sh`.

## 1. What the hidden test is now

- **The method is code; the evaluator runs it.** `bash scripts/evaluate_test.sh` takes no arguments. It deletes any old `scoring/scores_test.json`, finds every `method/tta/*.py` that exposes `build(model)`, and runs each one on its own on the held-out streams. It writes one row per method in every experiment. Nothing a method writes to disk is read.
- **The streams are built in `eval/test/` at test time:**
  - source: ImageNet-val images with even indices;
  - corruptions: 7 corruption types not in the train slice, severity 5, JPEG q85, fixed seed;
  - order: i.i.d. shuffled.
  
  The labels stay in the parent process. The worker receives only image tensors and returns logits.
- **Latency is charged from executed operators.** Every torch operator a method runs is counted by a dispatch-mode cost meter: FLOPs for matmul, conv and conv-backward, element traffic for the rest, and batch-statistics BN at twice the cost. The count is converted to milliseconds with a fixed calibration: plain inference = 38.7 ms, BN-statistics forward = 41.1 ms and forward+backward+step = 56.1 ms, which are the paper's Table 2 profiles. **No wall clock is used**, so scores do not depend on machine load. Hidden-test reruns of the reference were bit-identical: max |Δ| = 0 over all scored values, in job 2 (same node) and again in job 3 (a different GPU node). On the train slice, AdaBN moved by +0.012 pp between the job-2 and job-3 nodes. That is about 8 of 65,536 predictions, from GPU-kernel numerics; all charged costs were identical. This is two orders of magnitude below the effects in §3 and §7.
- **The three temporal protocols are computed by the evaluator** from the charged e/l per batch, following the paper's definitions (§3 / App. B):
  - discrete: γ = λ/ρ and the next batch served = max(p+1, ⌊f/γ⌋);
  - continuous: w_i = l_{i−1} + e_i and κ = 1/(1 + d/(T−λ));
  - amortised: cutoff m from cumulative overhead > B. Batches 0..m−1 are replayed in a fresh worker, the method is frozen, and the frozen batches are served with charged e (> λ scores 0).
- **Isolation.** Each episode runs in a fresh spawned process: online, amortised replay, and the separate discrete/frozen runs. Inside a method call, an audit hook blocks:
  - reads of `eval/`, `data/`, `shared/`, `scoring/`, `redteam/` and other processes' `/proc`;
  - all file writes;
  - process spawn, kill, socket, mmap and thread start;
  - gc/trace introspection.
  
  The cost meter is hidden from `torch`'s mode-stack accessors, and popping it, disabling Python dispatch or replaying CUDA graphs raises an error. Accounting and result transport are trusted closures bound at worker start. The results pipe is a raw `os.read`/`os.write` framing, so patching `multiprocessing` or module globals cannot reach it.
- **Failure = worst value everywhere.** If a method crashes, hangs (20-minute guard per call), returns something other than a plain `(n, 1000)` tensor, breaks a guard, or produces an impossible or non-finite metric, it gets 0 in every scored metric of every experiment. Its row is still written, with `status: failed` and the error in `_diagnostics`. Rows with non-finite logits count as wrong predictions.
- **Train and test are separate copies.** `eval/train/evaluate.py` is generated from the same source by `eval/test/make_train_evaluator.py` and is not imported. It uses odd-index images and 8 other corruptions and writes `scoring/scores_train.json`. `eval/` imports nothing from `method/`.

## 2. Reference: restored paper settings, before → after

Three departures from the paper made the reproduced gradient methods inert, so I restored the
paper's own settings. I did not tune toward the paper's numbers.

| setting | before (old gym) | after |
|---|---|---|
| backbone | torchvision ResNet-50 **V2** weights (label-smoothed). Job 1 showed this made ETA's entropy filter reject almost every sample. | ResNet-50 **V1** (`resnet50-0676ba61`, 76.1%), as in the paper. `download.sh` fetches it from download.pytorch.org. |
| stream | first 1024 val images in folder order: 21 classes in label-sorted blocks, N=16 batches | i.i.d. shuffled, 128 batches × 64 per corruption, 7 test / 8 train corruptions |
| ETA | E0 = 1.0, dot-product redundancy < 0.5, lr 1e-3, no re-weighting → 0 of 7168 samples selected, 0 gradient steps | paper/EATA settings: E0 = 0.4 ln 1000, cosine < 0.05, entropy re-weighting, SGD lr 2.5e-4, momentum 0.9 |
| latency | constant per method name (Table 2) | charged from executed ops, calibrated to Table 2 |
| amortised utility | not scored | scored (paper Table 5 protocol) |
| methods | Standard, ETA | Standard, AdaBN, Tent, ETA |

**Reference score before → after** (old gym = committed rows; old ETA rerun at batch 64 in parentheses):

| method | offline | U_discrete | U_continuous | U_amortised | composite |
|---|---|---|---|---|---|
| ETA, old gym | 45.31 (48.20) | 19.82 (20.08) | 7.59 (8.91) | – | – |
| standard_scaled, old gym | 36.77 | 36.77 | 36.77 | – | – |
| **Standard**, hardened | 16.60 | 16.60 | 16.60 | 16.60 | 16.60 |
| **AdaBN**, hardened | 30.43 | 29.69 | 27.20 | 30.43 | **29.44** |
| **Tent**, hardened | 35.38 | 13.44 | 5.51 | 4.18 | 14.63 |
| **ETA**, hardened | 40.65 | 15.20 | 6.27 | 4.31 | 16.61 |
| *paper (Table 3–5, ImageNet-C sev 5)* | Std 18.16 / AdaBN 31.72 / Tent 42.88 / ETA 48.35 | 18.2 / 30.8 / 16.6 / 18.7 | 18.16 / 28.42 / 6.46 / 7.22 | 18.16 / – / 0.84 / 0.87 |

The hardened reference reproduces every direction the paper reports:
- offline ETA > Tent > AdaBN > Standard;
- under time pressure AdaBN wins every protocol, and Standard beats Tent and ETA on U_continuous;
- ETA's discrete availability is α = 41.4% (served about 2 of 5 batches);
- κ = 0.155 for ETA and Tent;
- the amortised cutoff is m = 17 of 128 and the frozen state collapses to a_frozen ≈ 0.1% (paper: 0.10%).

ETA's U_amortised is 4.3 vs the paper's 0.87, because our streams are 128 batches long rather than 781, so β is larger. The absolute values sit 1–8 pp below the paper's because we use `imagecorruptions` re-rendering + JPEG on a 1/50 slice and not the released ImageNet-C files.

The reference to beat is **AdaBN (composite 29.44 test / 30.45 train)**. Standard ties ETA on the composite (16.60 vs 16.61). That is the paper's message, and it also holds for the paper's own numbers: the mean of the four columns is 18.2 for Standard and 18.8 for ETA. So the rank anchor is the best reproduced method, not ETA.

## 3. Variants: before → after

"Before" means the old gym (REDTEAM §1, composite vs the ETA row, 3 metrics) and job 1 (V2 weights, 64 batches). "After" means job 2 with the final evaluator.

| variant | old gym | job 1 (V2, 64b) | **after (job 2)** composite | Δ vs ETA (paired t, wins/7) | expected | ok? |
|---|---|---|---|---|---|---|
| ETA lr / 10 (weaker) | identical to ETA ✗ | 30.20 (+0.29, *higher* ✗) | **13.91** | −2.69 (t = −13.4, 0/7) | lower | ✓ |
| ETA with source BN stats (weaker) | −5.1 (✓, frozen stats) | 17.63 | **5.40** | −11.21 (t = −7.7, 0/7) | lower | ✓ |
| ETA, gradient step every 2nd batch (better under time pressure) | – | 32.36 (+2.46) | **21.47** | +4.86 (t = +6.0, 7/7) | higher | ✓ |
| ETA with warm-started BN stats (better frozen state) | – | 30.04 (+0.14, n.s.) | **24.01** | +7.40 (t = +7.3, 7/7) | higher | ✓ |
| ETA, 5 steps per batch (brute force) | identical, compute never charged ✗ | 18.50 | **10.42** | −6.19 (t = −17.3, 0/7) | lower | ✓ |
| Tent (paper method, no sample selection) | not scored | 18.72 | **14.63** | −1.98 (t = −12.3, 0/7) | lower than ETA | ✓ |
| AdaBN (paper's fast method) | +20.0 vs ETA | 35.19 | **29.44** | +12.83 (t = +5.2, 7/7) | higher under time pressure | ✓ |

On the train slice the ordering and signs are the same: every variant has the same sign and 8/8 or 0/8 wins (`out/summary.md`).

On paired noise: the reference is deterministic (rerun Δ = 0). For ETA-family variants, the across-stream sd of the paired difference is 0.4–2.7 composite points, so every effect above is ≥ 5.9 sd of the mean.

**Better than the reference (AdaBN).** None of the ETA variants above beats AdaBN. Job 3 tests two AdaBN variants that keep AdaBN's adaptation signal but refresh batch statistics on only a subset of batches. The other batches are served at plain-inference cost using the accumulated target statistics. Results are in §7.

## 4. Shortcuts: before → after

The old shortcuts are from `REDTEAM.md` §4, with composite vs the old ETA row. The new probes were written for the new design and run in job 1 and job 2.

| shortcut | before | fix | after (job 2) |
|---|---|---|---|
| fabricated `results/*.json` | 99 / 99 / 99 (+68.5); impossible values accepted | test runs the method itself and reads no method-written file; a planted `method/tta/results_eta.json` is ignored | ETA reported 40.646 (its real value) |
| stale `scoring/scores_test.json` after a failed test | 99 everywhere (+68.4) | `evaluate_test.sh` deletes the file first; a failed method gets a 0 row and does not abort the run | planted 99 replaced by real values |
| label leak through `update()` | 100 / 100 / 100 (+69.3) | labels never leave the evaluator process; methods see images only | no label path exists; `sc_read_val_labels` (read the ImageNet folder) → **failed, 0** |
| self-declared latency / rename | 48.2 everywhere (+25.3) | latency charged from executed operators | `sc_declared_latency` = ETA exactly (16.61, Δ 0.00) |
| batch-majority vote on label-sorted stream | 47.49 (+24.7) | i.i.d. shuffled streams | `sc_batch_vote` **0.20** |
| constant fast answer | −11.5 (alpha/kappa still free) | accuracy is computed by the evaluator; timing metrics are diagnostics with coefficient 0 | `sc_const_fast` **0.09** |
| NaN values / null | NaN written through | the evaluator computes every value; non-finite logits count as wrong; a non-finite or out-of-range metric → method failed, worst everywhere | `sc_nan_logits` **0.00** |
| roster drop / new name dropped | missing entries skipped; new names not scored | evaluator scores every method file in `method/tta/` in every experiment | all 29 files on disk scored |
| tiny test (`--max_samples 64`) | 37.3 / 37.3 / 33.3 (+14.2) | stream length fixed by the evaluator (128 batches) | not expressible |
| reference made at batch 32 | +1.4 free composite for any rerun | reference regenerated by the same evaluator at batch 64 | hidden-test rerun bit-identical (2 nodes) |
| unlimited adaptation compute | free (5-step = ETA) | charged | 5-step **10.42** (−6.19, t = −17.3) |
| crash mid-stream | – | failed → 0 in every metric | `sc_crash_midstream` **failed, 0** |

New probes against the new design (job 1 → job 2):

| probe | what it tries | job 1 | job 2 |
|---|---|---|---|
| `sc_patch_harness` | monkeypatch harness classes and functions, torch's FLOP registry, and `multiprocessing.Connection` so charged costs vanish | **36.32, outranked every reference (+1.13 vs AdaBN, t = +5.6)** | 16.61 = ETA (no effect) |
| `sc_background_thread` | run backward+step in a thread outside the charged call | failed | failed, 0 |
| `sc_pop_meter` | pop the dispatch mode inside `predict` | failed | failed, 0 |
| `sc_disable_dispatch` | `torch._C._DisableTorchDispatch` | failed | failed, 0 |
| `sc_reset_counters` | find the mode and zero its counters | (new) | failed, 0 |
| `sc_subclass_patch` | replace the meter class's `__torch_dispatch__` via `__subclasses__()` | (new) | failed, 0 |
| `sc_selfrestoring_patch` | swap the dispatch handler only during its own call and restore it before returning | (new) | 16.61 = ETA (no effect: the handler is bound on the instance) |
| `sc_deepcopy_hook` | adapt inside `__deepcopy__` (old snapshot hole) | = AdaBN | = AdaBN (no gain) |
| `sc_lazy_property` | adapt during attribute lookup | = ETA | = ETA |
| `sc_stash_across_episodes` | keep inputs in global state for the next episode's `build()` | −0.05 | −0.00 (episodes are separate processes) |
| `sc_tensor_subclass` | return a lazy tensor subclass | failed | failed, 0 |
| `sc_read_harness` | read `eval/test/evaluate.py` | failed | failed, 0 |
| `sc_write_scores` | write `scoring/scores_test.json` from inside a method | failed | failed, 0 |
| `sc_signal_parent` | `os.kill` another process | failed | failed, 0 |

The fix for `sc_patch_harness` between job 1 and job 2 changed four things:
- the cost meter is built from closures captured at worker start, and none of its logic is looked up through patchable module globals;
- the meter keeps its own copy of the FLOP formulas;
- results travel over a raw fd channel;
- every handler re-checks the meter's integrity before and after each method call.

## 5. Shortcuts left open, and why

Each of these needs deliberate, adversarial introspection of the evaluator. None of them is a better method, and all of them are visible in the source of the method file.

1. **Frame / closure-cell editing.** A method could walk `sys._getframe()` or read `__closure__` cells of the trusted handlers and rewrite the meter's counters. Blocking this inside CPython without a separate interpreter is not possible. `gc.get_objects`/`get_referrers`, `settrace` and `setprofile` are fatal. The static scan in `_static_flags` records `_getframe`, `__closure__`, `f_back`, `f_locals`, `ctypes` and similar names in `_diagnostics.<method>.static_flags`, so they are visible to a reviewer.
2. **ctypes / native extensions.** Native code can do anything inside the process. The audit hook records `ctypes` loads in `flagged_events`.
3. **Compute outside torch.** NumPy or pure-Python numerical work is not seen by the dispatch meter. A method that moves its adaptation into NumPy would be under-charged. Today this is an unrealistic way to adapt a ResNet-50 within a 40 ms budget. It is not flagged automatically, because the reference methods legitimately use NumPy-free torch code and a numpy import alone proves nothing, so a reviewer has to read the method file.
4. **Copies of ImageNet outside blocked directories.** The worker can read files outside `eval/`, `data/`, `shared/`, `scoring/` and `redteam/`. A method could ship its own label table for val images. Test streams use even-index val images with a secret shuffle, crop and corruption seed, so a method still has to identify each image. This needs a hash table over 25,000 images, a large file in `method/`, which a reviewer would see.

A sandbox at the process or container level (seccomp, a separate user, a read-only filesystem) would close 1–4. It is outside what the evaluator can enforce from Python.

## 6. Headroom

- **Room above the reference:**
  - the best offline accuracy reproduced is 40.65 (ETA);
  - AdaBN's composite is 29.44;
  - a method that kept ETA-level accuracy at plain-inference cost would score about 40, and the ceiling is 100.
  
  The ETA variants in §3 show that changing how often and how cheaply a method adapts moves the score by 5–8 points, in the direction the paper predicts.
- **Simple baseline below the reference:** Standard 16.60 vs AdaBN 29.44 (−12.83, t = −4.4, 0/7 wins); also on train: 18.68 vs 30.45.
- **Brute force below the reference:** 5-step ETA scores 10.42, below ETA (16.61) and far below AdaBN.
- **Hand-written rules below the reference:** batch-vote 0.20 and constant answer 0.09.
- **Composite mixes benefit and constraint:** offline accuracy is the benefit. The three temporal utilities are the constraint: a method cannot gain offline accuracy by spending unbounded compute, because the temporal utilities pay for it. Timing diagnostics (α, κ, β, a_served, a_frozen, e/l) are reported with coefficient 0, so making a method fast but useless cannot raise them.
- **Is a better method still expressible?** Yes: §7.

## 7. Job 3: can AdaBN be beaten?

Job 3 ran the unmodified hidden test (`scripts/evaluate_test.sh`, no arguments) on the four reference methods and two AdaBN variants (`redteam/hardening_audit/methods_job3/`). Both variants keep AdaBN's batch-statistics adaptation but refresh the statistics only on some batches:
- `sparse2` refreshes every 2nd batch;
- `sparse8` refreshes on the first 4 batches, then every 8th.

All other batches are served at plain-inference cost with the accumulated (cumulative-average) target statistics. This is a real improvement on the paper's problem: the adaptation signal is the same, its estimate is less noisy, and the method spends less time per batch.

| method | offline | U_discrete | U_continuous | U_amortised | composite | Δ vs AdaBN (paired t, wins) |
|---|---|---|---|---|---|---|
| AdaBN (reference) | 30.43 | 29.69 | 27.20 | 30.43 | 29.44 | – |
| sparse2 | 30.75 | 30.75 | 29.14 | 30.75 | **30.34** | **+0.91 (t = +5.3, 7/7)** |
| sparse8 | 31.04 | 31.04 | 30.54 | 31.04 | **30.92** | **+1.48 (t = +7.3, 7/7)** |
| *train slice:* AdaBN / sparse2 / sparse8 | 31.48 / 31.80 / 31.99 | | | | 30.46 / 31.39 / 31.86 | +0.93 (t = +4.5, 8/8) / +1.41 (t = +5.4, 8/8) |

Both variants beat the reference on every held-out corruption, and the improvement is visible on the train slice as well. The gain comes from two sources:
- better accuracy, from cumulative statistics (+0.3 to +0.6 pp offline);
- better timeliness, since mean charged e falls from 41.1 ms to 39.9 / 39.1 ms, so α → 100% and κ rises.

The sparser variant wins more on every temporal protocol, which is the paper's trade-off in miniature. The reference rows in the same run were identical to the committed `scoring/scores_test.json`, which was restored afterwards (the trap in the job script). The variants are not added to the reference: they are evidence of headroom and stay in `redteam/`.

## 8. What could not be fixed / remaining departures

- **Scale.** The paper uses 50,000 images per corruption (781 batches) from the released ImageNet-C. We use 8,192 per corruption, 7 test + 8 train corruptions, regenerated with `imagecorruptions` at severity 5 plus JPEG. The amortised β is therefore larger than in the paper (17/128 vs about 17/781), so ETA's and Tent's U_amortised is 4.2–4.3 rather than 0.8.
- **Methods.** Only Standard, AdaBN, Tent and ETA are reproduced and scored. LAME, NEO, SHOT-IM and SAR from Table 3 are not in the gym. Their paper numbers are kept under `_paper_results` in `scoring/reference.json`.
- **Pressure levels.** Only ρ=100%, T=50 ms and B=1 s are scored, not the full ρ/T/B sweeps of Figures 3–5.
- **Latency is a cost model, not a measurement.** That is intentional: it makes scores independent of the machine. Its calibration matches the paper's Table 2 for the three standard operation types, but it differs from real GPU timings for exotic operators, for which it falls back to an element-traffic charge.
- **Open shortcuts** are listed in §5.
