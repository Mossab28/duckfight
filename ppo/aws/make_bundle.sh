#!/usr/bin/env bash
# Builds ppo/aws/bundle.b64: everything the instance needs (~20 KB), to paste into one SSM command:
#   mkdir -p /opt/bundle && cd /opt/bundle && echo '<b64>' | base64 -d | tar xz && bash remote_sweep.sh 80 14
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d)
cp "$ROOT"/ppo/{sumo_env,train_ppo,export_ppo,league_eval}.py "$ROOT"/ppo/aws/remote_{sweep,finish}.sh "$T"/
cp "$ROOT"/duckfight-sumo/examples/smart_fighter.py "$T"/
cp "$ROOT"/fighter/results/smart-v3-parameters.json "$T"/
tar czf - -C "$T" . | base64 -w0 > "$ROOT"/ppo/aws/bundle.b64
wc -c "$ROOT"/ppo/aws/bundle.b64
