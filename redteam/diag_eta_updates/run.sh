#!/bin/bash
# CHECK (not a scored method): does the gym's ETA gradient step change any prediction on
# the 16-batch held-out streams? Replays the seed-0 streams through all ETA-family
# variants and writes redteam/diag_eta_updates/diag.json. No hidden test (diagnostic only).
set -euo pipefail
cd /home/user
python3 redteam/diag_eta_updates/diag.py
