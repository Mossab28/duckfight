#!/usr/bin/env bash
# Runs ON the AWS instance (Ubuntu 22.04 DLAMI, as root via SSM) from the unpacked bundle dir.
# Rebuilds the kit at the pinned commit, regenerates every league ONNX from its published
# parameters, then trains 4 PPO configs in parallel and evaluates them on seeds 301-306.
# Usage: bash remote_sweep.sh [MINUTES] [WORKERS_PER_CONFIG]
set -euxo pipefail
MINUTES=${1:-80}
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
cd $W && rm -rf ppo && mkdir ppo && cp $B/*.py ppo/ && cd ppo
PY=$W/duckfight-sumo/.venv/bin/python
nproc
# Shared warm start: clone smart-v3's commander once.
$PY train_ppo.py --out runs/bc --workers 16 --bc-episodes 6 --iterations 0 > bc.log 2>&1
run() { name=$1; shift; nohup $PY train_ppo.py --out runs/$name --workers $WORKERS --minutes $MINUTES --iterations 100000 "$@" > $name.log 2>&1 & }
run A-base     --init runs/bc/bc.pt --shaping 2.0 --timeout-penalty 0.1 --hold 5 --seed 1
run B-winseek  --init runs/bc/bc.pt --shaping 0.5 --timeout-penalty 0.5 --hold 5 --seed 2
run C-fast     --init runs/bc/bc.pt --shaping 2.0 --timeout-penalty 0.1 --hold 2 --seed 3
run D-scratch  --bc-episodes 0 --init-std 0.6 --shaping 2.0 --timeout-penalty 0.3 --hold 5 --seed 4
echo launched
