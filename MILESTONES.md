# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-12] - none
- Continued from previous agents' partial implementation
- Previous attempts failed with container build: FUSE errors in setup.sh due to GPFS mount
- Found scores.json was empty — no GPU results produced yet

### [2026-04-13] - none (submitting)
- Fixed container.def: install torch via `python3 -m pip install --break-system-packages` in `%post` section
- Previous setup.sh used `uv pip install` with GPFS cache, which caused "Transport endpoint is not connected" errors in fakeroot build
- New approach: pip extracts to /tmp first, avoiding GPFS copy issue
- torch 2.5.1 + torchvision 0.20.1 installed in container
- All 8 TTA methods implemented in method/tta_methods.py
- Full evaluation pipeline: discrete, continuous, amortised utility metrics
- reference.json filled with paper numbers
- submitting GPU job for evaluation

### [2026-04-14] - none (submitting, continued)
- Audited workspace from previous agent (reset to `none` from claimed `method_runs`)
- Found critical bugs and fixed:
  1. Model state not reset between corruptions (gradient methods carried over adapted weights)
  2. `torch.hub.load` replaced with `torchvision.models.resnet50` (avoids internet dependency on GPU nodes)
  3. `build_scores_json` aggregation bug: `np.mean` on list of dicts failed silently
  4. Added `__init__.py` to eval/ and method/ directories
  5. Fixed `reproduce.sh` PYTHONPATH (was pointing to wrong dir)
- Container.sif exists (1.6GB), ImageNet val (6.5GB), ResNet-50 weights (98MB) all verified
- Submitting GPU evaluation job

## Stop Justification
- Completed at milestone `none`.
