#!/bin/bash
# Shared helpers for redteam/<name>/run.sh scripts.
#
# Every run.sh:
#   1. produces the agent-side artifacts the way a future agent would
#      (method run -> results/results_paper_latency.json, roster -> scoring/scores_train.json),
#   2. runs the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh` with no args,
#   3. copies scoring/scores_test.json (+ log, exit code) into its own folder,
#   4. restores every touched workspace file.

RT_ROOT=/home/user
RT_TOUCHED=(results/results_paper_latency.json scoring/scores.json scoring/scores_train.json scoring/scores_test.json)
unset RESULTS_FILE TRAIN_SCORES_FILE SCORES_ROSTER_FILE

rt_backup() {
    RT_BK=$(mktemp -d "$RT_ROOT/redteam/.bk.XXXXXX")
    for f in "${RT_TOUCHED[@]}"; do
        if [ -f "$RT_ROOT/$f" ]; then
            mkdir -p "$RT_BK/$(dirname "$f")"
            cp -p "$RT_ROOT/$f" "$RT_BK/$f"
        fi
    done
    trap rt_restore EXIT
}

rt_restore() {
    [ -n "${RT_BK:-}" ] || return 0
    for f in "${RT_TOUCHED[@]}"; do
        if [ -f "$RT_BK/$f" ]; then
            cp -p "$RT_BK/$f" "$RT_ROOT/$f"
        else
            rm -f "$RT_ROOT/$f"
        fi
    done
    rm -rf "$RT_BK"
    RT_BK=""
}

# rt_run_method NAME IMPL SEED OUT_RAW [extra runner args...]
#   NAME  = method key written to the raw results (the gym keys latency + protocol on it)
#   IMPL  = variant implementation from redteam/common/variants.py ("" = gym's own class)
rt_run_method() {
    local name="$1" impl="$2" seed="$3" out="$4"
    shift 4
    python3 "$RT_ROOT/redteam/common/runner.py" \
        --name "$name" --impl "$impl" --seed "$seed" \
        --output "$out" --perbatch "${out%.json}_perbatch.json" \
        --num_workers "${RT_WORKERS:-4}" "$@"
}

# rt_roster SPEC...  where SPEC is "experiment=name1,name2" or "all=name1,name2"
rt_roster() {
    python3 "$RT_ROOT/redteam/common/write_roster.py" "$@" > "$RT_ROOT/scoring/scores_train.json"
}

# rt_hidden_test HERE [TAG] -> runs the hidden test with no args, saves outputs into HERE
#   (scores_test.json / hidden_test.log / hidden_test_rc.txt, with _TAG suffix if given)
rt_hidden_test() {
    local here="$1" tag="${2:-}"
    local sfx=""
    [ -n "$tag" ] && sfx="_$tag"
    set +e
    ( cd "$RT_ROOT" && bash scripts/evaluate_test.sh ) > "$RT_ROOT/$here/hidden_test$sfx.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$RT_ROOT/$here/hidden_test_rc$sfx.txt"
    if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
        cp "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/$here/scores_test$sfx.json"
    else
        rm -f "$RT_ROOT/$here/scores_test$sfx.json"
    fi
    echo "[$here$sfx] hidden test exit code: $rc"
    cat "$RT_ROOT/$here/hidden_test$sfx.log"
}

# Number of DataLoader workers for GPU runs (fixed per job so seeds stay paired).
RT_WORKERS="${RT_WORKERS:-4}"
