#!/bin/bash
# Hardening job 3: hidden test (unmodified, no arguments) on the reference methods plus two
# AdaBN variants with less per-batch overhead, to check that a genuinely better method beats
# the AdaBN reference by more than the paired noise. The reference-only
# scoring/scores_test.json is restored afterwards.
set -uo pipefail
cd /home/user
OUT=redteam/hardening_audit/out_job3
mkdir -p "$OUT"
echo "=== start $(date -Is)"
cp scoring/scores_test.json "$OUT/scores_test_reference_before.json"
copied=()
cleanup() {
    for f in "${copied[@]}"; do rm -f "method/tta/$f"; done
    cp "$OUT/scores_test_reference_before.json" scoring/scores_test.json
}
trap cleanup EXIT
for f in redteam/hardening_audit/methods_job3/*.py; do
    b=$(basename "$f"); cp "$f" "method/tta/$b"; copied+=("$b")
done
ls method/tta/
TEMPORA_RAW_OUT=$OUT/raw_test.json bash scripts/evaluate_test.sh 2>&1 | tee "$OUT/hidden_test.log"
echo "rc=${PIPESTATUS[0]}"
cp scoring/scores_test.json "$OUT/scores_test_all.json"
echo "=== train slice: adabn + variants $(date -Is)"
TEMPORA_RAW_OUT=$OUT/raw_train.json bash scripts/evaluate_train.sh \
    --methods adabn,var_better_adabn_sparse2,var_better_adabn_sparse8 \
    --output "$OUT/scores_train_all.json" 2>&1 | tee "$OUT/train.log"
echo "train rc=${PIPESTATUS[0]}"
TEMPORA_AUDIT_OUT=$OUT python3 redteam/hardening_audit/analyze.py 2>&1 | tee "$OUT/analyze.log"
python3 - <<'PY'
import json
a = json.load(open("redteam/hardening_audit/out_job3/scores_test_all.json"))
b = json.load(open("redteam/hardening_audit/out_job3/scores_test_reference_before.json"))
for exp, cfg in b["experiments"].items():
    for name, vals in cfg["results"].items():
        other = a["experiments"][exp]["results"][name]
        print("reference rows unchanged:", exp, name, all(abs(v - other[k]) < 1e-9 for k, v in vals.items()))
PY
echo "=== done $(date -Is)"
