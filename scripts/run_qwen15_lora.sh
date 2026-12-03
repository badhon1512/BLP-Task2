#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct + LoRA on all eight tracks, scored on dev-test.
# Safe to re-run: finished stages are skipped and training resumes from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

RUN=runs/qwen15_lora
GOLD=official/data/dev_test/all.jsonl
mkdir -p "$RUN"

train() {
    local name=$1
    shift
    [ -f "$RUN/$name/predictions.jsonl" ] && return
    uv run python scripts/train_lora.py --output-dir "$RUN/$name" "$@" >> "$RUN/$name.log" 2>&1
}

score() {
    uv run python official/scorer/task.py -g "$GOLD" -p "$1" --output-json "${1%.jsonl}_scores.json"
}

train 2B --subtask 2B
[ -f "$RUN/2B/predictions_scores.json" ] || score "$RUN/2B/predictions.jsonl" > "$RUN/2B_scores.txt" 2>&1

for lang in as hi bn en; do
    train "2A_$lang" --subtask 2A --langs "$lang"
done

cat "$RUN"/2A_*/predictions.jsonl "$RUN/2B/predictions.jsonl" > "$RUN/task.jsonl"
score "$RUN/task.jsonl" > "$RUN/all_scores.txt" 2>&1
echo "Done: $RUN/all_scores.txt"
