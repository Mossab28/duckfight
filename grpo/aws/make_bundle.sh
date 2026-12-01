#!/usr/bin/env bash
# Builds grpo/aws/bundle.b64 for one SSM command:
#   mkdir -p /opt/bundle && cd /opt/bundle && echo '<b64>' | base64 -d | tar xz && nohup bash remote_grpo.sh 55 14 > /opt/grpo.log 2>&1 &
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d)
PPO=${PPO_DIR:-$ROOT/ppo}
cp "$PPO"/{sumo_env,train_ppo,export_ppo,league_eval,kit_bench}.py "$T"/
cp "$ROOT"/grpo/{reward,train_grpo}.py "$ROOT"/grpo/aws/remote_{grpo,finish_grpo}.sh "$ROOT"/grpo/init/*.pt "$T"/
cp "$ROOT"/fighter/smart_fighter.py "$T"/
cp "$ROOT"/fighter/results/smart-v3-parameters.json "$T"/
tar czf - -C "$T" . | base64 -w0 > "$ROOT"/grpo/aws/bundle.b64
wc -c "$ROOT"/grpo/aws/bundle.b64
