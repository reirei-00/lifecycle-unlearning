#!/bin/bash
# All stages of the given runs, one after another. Usage: PY=python ./run_all.sh 1 2 3
cd "$(dirname "$0")" || exit 1
for r in "$@"; do
  d="../runs/run$r"; mkdir -p "$d"
  for st in teach comparison unlearn quantize finetune; do
    echo "$(date +%H:%M) run $r: $st"
    "${PY:-python}" run.py "$st" --run "$r" $EXTRA > "$d/$st.log" 2>&1 || { echo "FAILED: run $r, $st"; tail -5 "$d/$st.log"; exit 1; }
  done
  # The relearning tests need the unlearned model. We keep the other weights only for run 1.
  [ "$r" = 1 ] || rm -rf "$d/taught" "$d/comparison"
done
echo "$(date +%H:%M) all done"
