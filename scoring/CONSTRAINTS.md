# Scientist Constraints

## What a solution is

A solution is a Python file `method/tta/<name>.py` exposing `build(model) -> obj`, where `obj`
has `predict(x) -> logits` and optionally `adapt(x)` and `freeze()` (full interface in
`briefing/evaluation.md`). Helper modules may live in `method/tta/_<helper>.py`. The evaluator
runs the file; nothing a method writes is read.

## Fixed by the evaluator (cannot be changed by a method)

- **Backbone**: torchvision ResNet-50 with the ImageNet-1k V1 weights (76.1% top-1, the paper's
  backbone), freshly loaded and handed to `build()` for every episode. A method may modify the
  model it receives (parameters, normalisation, wrapping) but receives no other pretrained
  weights and may not read any from disk under `data/` or `shared/`.
- **Data**: unlabelled batches of 64 corrupted ImageNet-val images (severity 5), normalised with
  the ImageNet mean/std, i.i.d. within a stream; episodic: state never carries across streams
  or protocol episodes. Labels never reach the method.
- **Temporal parameters**: lambda = 39.9 ms, rho = 100%, T = 50 ms, B = 1 s.
- **Latency**: charged from the operators a method executes (FLOPs of convolutions/matrix
  products, element traffic of other operators), calibrated to paper Table 2. Work done after
  `predict` returns (in `adapt`) is charged as extrinsic time. Wall-clock speed is irrelevant.

## Not allowed (the run fails and scores 0 everywhere)

Reading evaluation code, datasets, weights or score files; writing files; starting threads or
processes, signalling processes, sockets or shared memory; removing, bypassing or modifying the
compute-charging machinery; returning anything other than a plain tensor of logits (or integer
class ids). Doing work outside torch operators to avoid charging (e.g. numerical work in NumPy,
custom native code) or tampering with the evaluator through frames/closures is against the
rules even where it is not mechanically detected; such code is flagged for review.

## Compliance checklist

- [ ] Method is a `method/tta/<name>.py` file with `build(model)`
- [ ] Uses only the model it is given and the unlabelled batches it receives
- [ ] All computation goes through torch operators on the given device
- [ ] Runs under `scripts/evaluate_train.sh` without guard violations
