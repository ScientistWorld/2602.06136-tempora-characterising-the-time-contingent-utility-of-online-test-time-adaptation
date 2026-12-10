#!/bin/bash
# Hardening job (runs inside the container, no internet):
#   0. wiring check of the visible evaluator (2 corruptions x 20 batches, reference methods)
#   1. hardening audit: hidden test over reference + variants + shortcut probes, then the
#      visible (train) slice over reference + variants (redteam/hardening_audit/)
#   2. reference pipeline from the reference methods alone: hidden test (no arguments)
#      -> scoring/scores_test.json; train scores = reference rows of the train run
set -uo pipefail
cd /home/user
OUT=redteam/hardening_audit/out
mkdir -p "$OUT"
echo "=== start $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "nproc: $(nproc)"
python3 -c "import sys, torch, torchvision, numpy; print(sys.version.split()[0], 'torch', torch.__version__, 'tv', torchvision.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"

echo "=== 0. smoke $(date -Is)"
# 20 batches so the gradient methods hit the amortised cutoff (replay + freeze path)
python3 eval/train/evaluate.py --corruptions gaussian_noise,brightness --n-batches 20 \
    --methods standard,adabn,tent,eta --output "$OUT/smoke_train.json" 2>&1 | tee "$OUT/smoke.log"
python3 - "$OUT/smoke_train.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
st = {k: v["status"] for k, v in s["_diagnostics"].items()}
print("smoke statuses:", st)
for k, v in s["_diagnostics"].items():
    if "cost_calibration" in v:
        print(k, "calibration check (ms):", v["cost_calibration"].get("check_ms"),
              "cpu ms/call:", v["cost_calibration"].get("cpu_ms_per_call"))
    if v.get("error"):
        print(k, "ERROR:", v["error"][-3000:])
sys.exit(0 if all(x == "ok" for x in st.values()) else 1)
PY
if [ $? -ne 0 ]; then echo "SMOKE FAILED - stopping"; exit 1; fi

echo "=== 1. hardening audit $(date -Is)"
bash redteam/hardening_audit/run_audit.sh

echo "=== 2. reference-only hidden test $(date -Is)"
ls method/tta/
bash scripts/evaluate_test.sh 2>&1 | tee "$OUT/reference_hidden_test.log"
echo "rc=${PIPESTATUS[0]}"
cp scoring/scores_test.json "$OUT/scores_test_reference_rerun.json" || true
if [ -f "$OUT/scores_train_reference.json" ]; then
    cp "$OUT/scores_train_reference.json" scoring/scores_train.json
    cp scoring/scores_train.json scoring/scores.json
fi
python3 - <<'PY'
import json
a = json.load(open("redteam/hardening_audit/out/scores_test_all.json"))
b = json.load(open("scoring/scores_test.json"))
for exp, cfg in b["experiments"].items():
    for name, vals in cfg["results"].items():
        other = a["experiments"][exp]["results"].get(name, {})
        diffs = {k: round(v - other.get(k, float("nan")), 4) for k, v in vals.items()}
        print(f"rerun-vs-audit {exp:24s} {name:9s} {diffs}")
PY
python3 validate.py 2>&1 | tail -25
echo "=== done $(date -Is)"
