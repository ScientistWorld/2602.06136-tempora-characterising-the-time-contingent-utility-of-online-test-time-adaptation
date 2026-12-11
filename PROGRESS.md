# Progress

Current milestone: **secondary_claims**. The full hardening record, including the before/after tables, the shortcut audit and the open issues, is in `HARDENING.md`.

## State of the gym

**Methods** (`method/tta/`): `standard.py`, `adabn.py`, `tent.py` and `eta.py`. These are the paper's Standard, AdaBN, Tent and ETA, with the paper's hyperparameters and the ResNet-50 V1 backbone. Each file exposes `build(model)`, which returns an object with `predict(x)` and optionally `freeze()`. The interface is in `briefing/evaluation.md`.

**Evaluation:**
- `scripts/evaluate_train.sh` runs `eval/train/evaluate.py` on the visible slice (odd-index ImageNet-val images, 8 corruptions) and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` runs `eval/test/evaluate.py` on the hidden slice (even-index images, 7 other corruptions) and writes `scoring/scores_test.json`. It takes no arguments.
- Both evaluators build their streams themselves, run each method in isolated worker processes, and charge latency from executed operators. They compute offline accuracy and the three Tempora utilities themselves.

**Scores:** `scoring/scores.json` and `scores_train.json` hold the train-slice reference rows. `scores_test.json` holds the hidden-test reference rows. The reference to beat is AdaBN: composite 29.44 on test, 30.45 on train.

**Pipeline:**
- `scripts/download.sh` fetches the V1 weights and ImageNet val.
- `scripts/run.sh` regenerates every reference score.
- `scripts/reproduce.sh` runs both.

## Results (hidden test, paper in parentheses)

| method | offline | U_discrete ρ=100% | U_continuous T=50 ms | U_amortised B=1 s |
|---|---|---|---|---|
| Standard | 16.60 (18.16) | 16.60 (18.2) | 16.60 (18.16) | 16.60 (18.16) |
| AdaBN | 30.43 (31.72) | 29.69 (30.8) | 27.20 (28.42) | 30.43 |
| Tent | 35.38 (42.88) | 13.44 (16.6) | 5.51 (6.46) | 4.18 (0.84) |
| ETA | 40.65 (48.35) | 15.20 (18.7) | 6.27 (7.22) | 4.31 (0.87) |

Headroom check: two AdaBN variants that refresh statistics less often beat the AdaBN reference on the hidden test, by +0.91 and +1.48 composite (paired t = 5.3 and 7.3, 7/7 corruptions). See `HARDENING.md` §7.

## Not done

- LAME, NEO, SHOT-IM and SAR are not reproduced.
- The ρ/T/B sweeps of Figures 3–5 are not run; only one pressure level per protocol is scored.
- The streams are 1/50 of the paper's length, regenerated with `imagecorruptions`.
