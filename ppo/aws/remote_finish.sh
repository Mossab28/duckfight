#!/usr/bin/env bash
# Runs ON the instance after the sweep: export each config's best/last checkpoint,
# evaluate on selection seeds 301-306 against the league, print a summary.
# Sealed seeds 601-610 are NOT used here.
set -ux
cd /opt/duck/ppo
PY=/opt/duck/duckfight-sumo/.venv/bin/python
mkdir -p onnx results
for d in runs/A-* runs/B-* runs/C-* runs/D-*; do
  n=$(basename $d)
  for k in best last; do
    [ -f $d/$k.pt ] && $PY export_ppo.py $d/$k.pt onnx/$n-$k.onnx 2>&1 | grep -v onnxruntime
  done
done
$PY league_eval.py onnx/*.onnx /opt/duck/duckfight-sumo/policies/smart-v3.onnx --seeds 301-306 --jobs $(nproc) --out results/sweep-301-306.json 2>&1 | grep -v onnxruntime | tee results/sweep-301-306.txt
for d in runs/*/; do echo "$d $(grep -c '"it"' $d/log.jsonl) iterations; $(tail -1 $d/log.jsonl | cut -c1-200)"; done
# Small artifacts to copy back (base64 tar, ~100-200 KB): checkpoints + logs + eval.
tar czf /opt/duck/sweep-artifacts.tgz runs/*/best.pt runs/*/last.pt runs/*/log.jsonl results
ls -la /opt/duck/sweep-artifacts.tgz
