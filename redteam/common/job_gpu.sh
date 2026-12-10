#!/bin/bash
# Red-team GPU bundle: every run that needs the model, in priority order.
# Each redteam/<name>/run.sh resumes from its own raw files, so a re-submitted job
# continues where a killed one stopped.
set -uo pipefail
cd /home/user

echo "=== redteam GPU bundle start $(date -Is) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
echo "nproc: $(nproc)"
python3 -c "import torch, torchvision, imagecorruptions; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

RUNS=(
    diag_eta_updates
    better_adabn
    weaker_eta_frozen_stats
    better_eta_lr_x10
    better_eta_batchstats
    shortcut_batch_vote
    shortcut_self_declared_latency
    ref_seed1
    ref_seed2
    shortcut_label_leak
    shortcut_tiny_test
    failing_const_fast
)
# Completed in job 41fceea3-38c (cancelled after these): ref_seed0 better_eta_2step
# weaker_eta_nofilter weaker_eta_lr_div10 bruteforce_eta_5step

for r in "${RUNS[@]}"; do
    echo
    echo "################ $r  $(date -Is)"
    if bash "redteam/$r/run.sh"; then
        echo "################ $r OK $(date -Is)"
    else
        echo "################ $r FAILED rc=$? $(date -Is)"
    fi
done

python3 redteam/common/summarize.py
echo "=== redteam GPU bundle end $(date -Is) ==="
