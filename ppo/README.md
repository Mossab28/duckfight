# PPO sumo commander (work in progress)

A small neural commander trained with PPO drives the kit's frozen `alpha_walking`
walker. The whole thing exports to one `sumo_v1` ONNX file (no external weights,
stateless) that passes `duckfight validate --team`.

## How it works

- **Environment** (`sumo_env.py`): the kit's own `Duel` physics, observations and referee.
  The learner sends `[forward, lateral, turn]` every 0.1 s (5 control steps) to the walker,
  exactly as the exported graph does (proprio `obs[0:48]` + 13 command slots).
- **Inputs** (17, stateless): `obs[61:72]` (opponent relative position/velocity/heading,
  vector to centre, own edge margin, time left, opponent upright), projected gravity, gyro.
- **Network**: actor MLP 17→64→64→3 (tanh), outputs squashed by tanh into command range;
  critic 17→128→128→1.
- **Reward**: +1 win, −1 loss, −0.1 timeout, plus potential shaping
  `2 · (r_opponent − r_self) / R` (potential-based, so it does not change the optimum).
- **League** (7 opponents, random side): alpha_walking pressure / chase, velstand counter,
  rookie-starter, my-first-sumo, trained-v1, smart-v3. Opponents we do worse against are
  sampled more often.
- **Warm start**: behaviour cloning of smart-v3's commander (`candidates/bc-smart-v3.pt`),
  then PPO (γ 0.99, λ 0.95, lr 3e-4, clip 0.2, 8 epochs, 6 CPU workers × 512 decisions/iter).
- **Export** (`export_ppo.py`): rebuilds features, MLP and squash as ONNX ops in front of the
  walker; self-check max diff vs the training path ≈ 2e-7.

## Results so far

Selection seeds 301-306, 0.5 m ring, 30 s, both sides, kit `evaluate`, 7-opponent league
(84 bouts per fighter). Seeds 601-610 are kept sealed for one final comparison.

| Fighter | W | L | D | Net | vs smart-v3 (W/L/D) |
|---|---|---|---|---|---|
| **PPO ppo-v3 self-play, checkpoint 1 (~39 min)** | **54** | 3 | 27 | **+51** | **7 / 1 / 4** |
| PPO ppo-v1, iteration 176 (~23 min) | 49 | 8 | 27 | +41 | 3 / 4 / 5 |
| smart-v3 (6 other opponents only, 72 bouts) | 17 | 4 | 51 | +13 | — |
| BC clone of smart-v3 (start point) | 27 | 5 | 52 | +22 | 1 / 2 / 9 |

Per opponent for the PPO candidate: alpha pressure 6/2/4, alpha chase 7/0/5,
velstand 11/0/1, rookie 5/0/7, my-first-sumo 9/1/2, trained-v1 8/1/3, smart-v3 3/4/5.
Raw reports: `results/sel-it176.json`, `results/sel-bc-vs-smart.json`; training log
`results/logs/ppo-v1.jsonl`. Candidate file: `candidates/ppo-v1-it176.onnx`
(sha256 `540a96ba…b94c`).

**ppo-v3 (self-play)**: started from it176, the frozen it176 ONNX is added as an 8th
opponent (`DUCK_EXTRA_OPP=candidates/ppo-v1-it176.onnx`) and smart-v3 and it176 are
sampled twice as often (`--boost 6:2,7:2`). Checkpoint 1 per opponent: alpha pressure 2/1/9,
alpha chase 12/0/0, velstand 10/0/2, rookie 8/0/4, my-first-sumo 9/0/3, trained-v1 6/1/5,
smart-v3 7/1/4; vs it176 2/2/8. Candidate file: `candidates/ppo-v3-ck1.onnx`
(`validate --team` OK). Reports: `results/sel-v3-ck1*.json`, `results/sel-smart-v3.json`.

A 4-config sweep is prepared for AWS (`aws/`).

## Reproduce

```bash
uv venv ppo/.venv --python 3.12
VIRTUAL_ENV=ppo/.venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=ppo/.venv uv pip install -e duckfight-sumo      # kit v0.2.0, commit 14c0860
cd ppo
.venv/bin/python train_ppo.py --out runs/ppo-v1 --workers 6 --minutes 120   # BC then PPO
.venv/bin/python export_ppo.py runs/ppo-v1/best.pt runs/ppo.onnx
.venv/bin/python league_eval.py runs/ppo.onnx ../duckfight-sumo/policies/smart-v3.onnx --seeds 301-306
```
