> **Superseded (2026-12-11):** this note describes the earlier artifact-averaging evaluator and the `results/` pipeline, both of which have been removed. The current design is described in `HARDENING.md` and `briefing/evaluation.md`.

# Verification Report

## Initial Assessment
The workspace contained a working Tempora reproduction with public
`scores.json` for ETA and a scaled Standard baseline over offline accuracy,
hard-deadline discrete utility, and tight-threshold continuous utility. The
claimed `core_claim_plus` milestone is justified by the completed
1024-sample, all-corruption run and by train/test score slices using the same
method roster. The only stale state at the start of final verification was a
pending AdaBN expansion submission, which is useful future coverage but not
required for the current milestone.

## Issues Found
- Minor: `action.yaml` still requested an optional AdaBN expansion job instead
  of ending the verified final state.
- Minor: `MILESTONES.md` still described continuing to that optional expansion
  before final stop.
- Cosmetic: the repository has unrelated dirty files from the surrounding
  workflow (`README.md`, `manifest.json`, and `trajectory/` deletions). These
  were not part of the reproduction gym and were left untouched.
- No critical issues were found in method/problem separation, score validity,
  train/test wiring, or download portability.

## Fixes Applied
- Confirmed `python3 validate.py --compare` passes, including import
  separation, output-based evaluation, train/test consistency, and score
  comparison checks.
- Verified the two URLs in `scripts/download.sh` resolve with HTTP 200 and
  that committed code does not reference `/home/user/shared`.
- Updated the milestone stop justification to describe the verified final
  state.
- Set `action.yaml` to `done` with milestone `core_claim_plus`.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced
core claim. Evaluation code reads method-produced artifacts and does not import
from `method/`; problem-facing documents are method-agnostic; scoring avoids
wall-clock speed as a direct metric; train/test artifacts are present and use
matching method keys. The main limitation is coverage: the public final score
contains ETA and `standard_scaled` only, while more methods and full-scale
ImageNet-C would be needed for higher milestones.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled public-data setup with final public scores covering
  ETA and `standard_scaled`; full ImageNet-C and broader method coverage remain
  future work.
