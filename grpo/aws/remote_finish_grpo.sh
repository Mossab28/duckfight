#!/usr/bin/env bash
# Runs ON the instance after training: export best/last, eval on 301-306 vs the league.
set -ux
export DUCK_LEAGUE=kit
cd /opt/duck/grpo
PY=/opt/duck/duckfight-sumo/.venv/bin/python
mkdir -p onnx results
for d in runs/G*; do
  n=$(basename $d)
  for k in best last; do
    [ -f $d/$k.pt ] && $PY ../ppo/export_ppo.py $d/$k.pt onnx/$n-$k.onnx 2>&1 | grep -v onnxruntime
  done
done
cp ppo-v3-ck1.pt /tmp/ 2>/dev/null; $PY ../ppo/export_ppo.py ppo-v3-ck1.pt onnx/ref-ppo-v3-ck1.onnx 2>&1 | grep -v onnxruntime
$PY ../ppo/kit_bench.py onnx/*.onnx --seeds 301-306 --radii ${RADII:-1.0,0.5} --jobs $(nproc) --out results/grpo-301-306.json 2>&1 | grep -v onnxruntime | tee results/grpo-301-306.txt
for d in runs/*/; do echo "$d $(grep -c '"it"' $d/log.jsonl) it; $(tail -1 $d/log.jsonl | cut -c1-220)"; done
tar czf /opt/duck/grpo-artifacts.tgz runs/*/best.pt runs/*/last.pt runs/*/log.jsonl results onnx/*best.onnx
ls -la /opt/duck/grpo-artifacts.tgz
