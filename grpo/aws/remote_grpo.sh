#!/usr/bin/env bash
# Runs ON the AWS instance (Ubuntu 22.04 DLAMI, root via SSM) from the unpacked bundle dir.
# Same kit setup as ppo/aws/remote_sweep.sh, then 3 GRPO configs in parallel, then
# export + selection eval on seeds 301-306 (601-610 stay sealed).
# Usage: bash remote_grpo.sh [MINUTES] [WORKERS_PER_CONFIG]
set -euxo pipefail
MINUTES=${1:-55}
WORKERS=${2:-14}
B=$(pwd)
W=/opt/duck
mkdir -p $W && cd $W
export HOME=/root PATH=/root/.local/bin:$PATH
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d duckfight-sumo ] || git clone https://github.com/picsoung/duckfight-sumo.git
cd duckfight-sumo && git checkout -q 14c08608d6d3b361f910a9c4388375c18cce85f6
uv sync --locked -q
uv run duckfight fetch-baselines || uv run duckfight fetch-baselines policies
uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
cp $B/smart_fighter.py examples/
mk() { [ -f policies/$1.onnx ] || uv run python examples/make_fighter.py --output policies/$1.onnx "${@:2}"; }
mk rookie-starter --speed 0.45 --edge-margin 0.12 --turn-gain 2.0 --turn-limit 0.8 --alignment-floor 0.0
mk my-first-sumo --speed 0.4 --edge-margin 0.16 --turn-gain 2.0 --turn-limit 0.8 --alignment-floor 0.0
mk trained-v1 --speed 0.4632556971899377 --edge-margin 0.12411157244035843 --turn-gain 2.066970862967815 --turn-limit 0.4 --alignment-floor 0.40764702652246126
[ -f policies/smart-v3.onnx ] || uv run python examples/smart_fighter.py --output policies/smart-v3.onnx --params $B/smart-v3-parameters.json
sha256sum policies/*.onnx
cd $W && rm -rf ppo grpo && mkdir ppo grpo
cp $B/sumo_env.py $B/train_ppo.py $B/export_ppo.py $B/league_eval.py ppo/
cp $B/reward.py $B/train_grpo.py $B/remote_finish_grpo.sh grpo/ && cp $B/*.pt grpo/
cd grpo
PY=$W/duckfight-sumo/.venv/bin/python
nproc
run() { name=$1; shift; nohup $PY train_grpo.py --out runs/$name --workers $WORKERS --minutes $MINUTES "$@" > $name.log 2>&1 & }
# Kit league + 1 m ring (decision 01/12 14:40: train everything at 1 m).
export DUCK_LEAGUE=kit DUCK_RADII=1.0
# At 1 m ppo-v3-ck1 mostly draws: corrected potential shaping gives the group a signal to close in.
run G4-1m-shape --init ppo-v3-ck1.pt --group 8 --beta 0.0  --draw-penalty 0.5 --shaping 0.5 --seed 31
run G5-1m-kl    --init ppo-v3-ck1.pt --group 8 --beta 0.02 --draw-penalty 0.5 --shaping 0.5 --seed 32
echo launched
