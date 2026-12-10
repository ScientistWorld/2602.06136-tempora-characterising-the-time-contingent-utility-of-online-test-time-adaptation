#!/bin/bash
# TEMPORARY (red-team audit, iteration 10): runs the red-team GPU bundle.
# The original scripts/run.sh is restored from git after this job.
set -uo pipefail
cd /home/user
bash redteam/common/job_gpu.sh 2>&1 | tee -a redteam/job_gpu.log
