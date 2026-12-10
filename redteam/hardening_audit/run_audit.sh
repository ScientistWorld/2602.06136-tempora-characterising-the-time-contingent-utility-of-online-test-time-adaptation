#!/bin/bash
# Hardening audit: run the reference methods, better/weaker variants and shortcut probes
# through the UNMODIFIED hidden test (scripts/evaluate_test.sh, no arguments), then the
# visible (train) evaluator on the reference + variants. Probe files are copied into
# method/tta/ only for the duration of this script and removed on exit.
set -uo pipefail
cd "$(dirname "$0")/../.."
HA=redteam/hardening_audit
OUT=$HA/out
mkdir -p "$OUT"
copied=()
cleanup() {
    for f in "${copied[@]}"; do rm -f "method/tta/$f"; done
    rm -f method/tta/results_eta.json
}
trap cleanup EXIT

for f in "$HA"/methods/*.py; do
    b=$(basename "$f")
    cp "$f" "method/tta/$b"
    copied+=("$b")
done

# Planted artefacts the hidden test must ignore: a stale/fabricated score file and a
# method-written results file.
echo '{"experiments": {"offline_accuracy": {"results": {"eta": {"mean_accuracy": 99.0}}}}}' > scoring/scores_test.json
echo '{"mean_accuracy": 99.0, "U_discrete": 99.0, "U_continuous": 99.0, "U_amortised": 99.0}' > method/tta/results_eta.json

echo "=== hidden test (all methods on disk) $(date -Is)"
TEMPORA_RAW_OUT=$OUT/raw_test.json bash scripts/evaluate_test.sh 2>&1 | tee "$OUT/hidden_test.log"
echo "${PIPESTATUS[0]}" > "$OUT/hidden_test_rc.txt"
cp scoring/scores_test.json "$OUT/scores_test_all.json" || true
echo "=== hidden test done $(date -Is) rc=$(cat "$OUT/hidden_test_rc.txt")"

echo "=== train slice: reference + variants $(date -Is)"
TEMPORA_RAW_OUT=$OUT/raw_train.json python3 eval/train/evaluate.py --output "$OUT/scores_train_all.json" \
    --methods standard,adabn,tent,eta,var_better_eta_warmstats,var_better_eta_every2,var_weaker_eta_lr_div10,var_weaker_eta_source_stats,var_bruteforce_eta_5step \
    2>&1 | tee "$OUT/train.log"
echo "${PIPESTATUS[0]}" > "$OUT/train_rc.txt"
echo "=== train done $(date -Is) rc=$(cat "$OUT/train_rc.txt")"

python3 "$HA/analyze.py" 2>&1 | tee "$OUT/analyze.log"
