# Evaluation

How success is measured. Describes the protocol, metrics, method interface and cost model;
it does not prescribe an adaptation algorithm.

## Running it

- `bash scripts/evaluate_train.sh [--methods a,b] [--n-batches N] [--corruptions c1,c2] [--smoke] [--output PATH]`
  — visible slice, writes `scoring/scores_train.json` (`scripts/evaluate.sh` writes the same to
  `scoring/scores.json`). `--smoke` runs 2 corruptions x 3 batches as a wiring check.
- `bash scripts/evaluate_test.sh` — hidden slice, takes no arguments, scores every method on
  disk, writes `scoring/scores_test.json` (any previous file is deleted first).

Both evaluators run every `method/tta/*.py` file (files starting with `_` are helpers), each
in sandboxed worker processes, and recompute every number from the predictions they receive.

## Method interface

```python
# method/tta/my_method.py
def build(model):        # model: torchvision ResNet-50 (ImageNet-1k V1 weights), eval mode, on GPU
    return MyMethod(model)

class MyMethod:
    def predict(self, x):    # x: (64, 3, 224, 224) float tensor, ImageNet-normalised, unlabelled
        return logits         # (64, 1000) float tensor (or (64,) int class ids)
    def adapt(self, x):      # optional: work done after the answer is emitted (same batch x)
        ...
    def freeze(self):        # optional: called once when the amortised budget runs out;
        ...                   #   afterwards only predict() is called
```

- A fresh model and a fresh `build()` happen for every stream and every protocol episode, in a
  new process; no state survives between them. Torch/NumPy/random are seeded identically.
- `predict` must return a plain `torch.Tensor`; non-finite rows count as wrong answers.
- Helpers: `method/tta/_helper.py`, imported as `import _helper`.
- Workers cannot read `eval/`, `data/`, `shared/`, `scoring/`, write files, start threads or
  processes, signal processes, open sockets/shared memory, or alter the cost accounting. Any
  violation, exception or malformed output fails the method: 0 in every metric.

## Cost model (latency)

Latency is charged, not timed: every torch operator a call executes is counted (FLOPs of
convolutions and matrix products, separately for forward and backward; element traffic of
all other non-view operators; normalisation with batch statistics counts a statistics pass).
Rates are calibrated once per worker so that, at batch 64,

| workload | charged |
|---|---|
| standard ResNet-50 forward (eval mode) | 38.7 ms |
| forward normalising with batch statistics | 41.1 ms |
| entropy backward + SGD step on normalisation affine parameters | 56.1 ms |

(Tempora paper, Table 2). Charges are deterministic and independent of hardware and load.
`predict` time is the intrinsic latency `e_i`; `adapt` time is the extrinsic latency `l_i`.

## Streams

Severity-5 corruptions from the canonical `imagecorruptions` operators (ImageNet-C recipe:
resize 256, centre crop 224, corrupt, JPEG q85), batches of 64 sampled i.i.d. (1000 classes,
shuffled). 128 batches per corruption stream.

- Visible slice: 8 corruption types (gaussian_noise, impulse_noise, defocus_blur, zoom_blur,
  snow, brightness, contrast, pixelate), odd-numbered ImageNet-val images.
- Hidden slice: 7 other corruption types, even-numbered ImageNet-val images, fixed seeds.

## Protocols and metrics (lambda = 39.9 ms)

For each stream the evaluator runs three episodes:

1. **Online pass** (the stream waits for every update).
   - `offline_accuracy.mean_accuracy`: mean top-1 accuracy over all batches.
   - `continuous_utility_T50.U_continuous` = mean_i a_i * kappa_i with wait w_i = l_{i-1} + e_i,
     delay d_i = max(0, w_i - lambda), kappa_i = 1 / (1 + d_i / (T - lambda)), T = 50 ms.
   - Budget cutoff m = number of leading batches whose cumulative overhead
     sum max(0, e_i + l_i - lambda) stays within B = 1000 ms.
2. **Amortised episode** (only if the budget runs out): the first m batches are replayed with
   adaptation, `freeze()` is called, the remaining batches are served by `predict()` alone;
   any frozen batch whose latency exceeds lambda (overhead the budget no longer covers) scores 0.
   `amortised_utility_B1.U_amortised` = beta * a_adapt + (1 - beta) * a_frozen, beta = m / N.
3. **Discrete episode**: batches arrive every gamma = lambda / rho (rho = 100%); a busy
   pipeline serves the most recent arrived batch when it frees up, skipped batches score 0.
   `discrete_utility_100.U_discrete` = (sum of accuracies of served batches) / N.

All metrics are percentages averaged over streams (higher is better). Diagnostics: `alpha`
(served %), `a_served`, `a`, `kappa`, `beta`, `a_adapt`, `a_frozen`.

## Ranking

Each experiment has weight 0.25; primary metrics have coefficient 1, diagnostics 0. The
composite is the sum of weight x coefficient x metric, i.e. the mean of the four primaries.
Reference values are in `scoring/reference.json` and `scoring/TARGETS.md`.
