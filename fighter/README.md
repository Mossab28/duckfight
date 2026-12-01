# smart-v3 — DuckFightClub sumo fighter

Physical AI Builders Day, Paris, 1 December 2026 — Track 1 (DuckFightClub).

`smart-v3.onnx` is a self-contained `sumo_v1` policy (input `[1,72]`, output
`[1,14]`, ~0.8 MB, ~0.5 ms CPU inference). It embeds the frozen official
**Alpha Walking** network and a scripted tactical commander written during the
hackathon, whose nine parameters were tuned by CPU cross-entropy search in real
MuJoCo bouts.

## Strategy

Every control step the commander reads the opponent's relative position and
velocity, the vector to the ring centre and its own edge margin, then sends a
forward speed and yaw rate to the walker:

- **Lead the opponent**: aim at its predicted position ~0.1 s ahead.
- **Charge**: when the opponent is closer than 16 cm and well aligned, step up
  to 0.52 m/s instead of the 0.40 m/s cruise speed.
- **Edge safety**: when its own margin to the ring edge falls under ~10 cm, steer
  back to the centre.
- A "push outward" bias (aim past the opponent, away from the centre) was
  implemented too; the search drove it to **0**: it caused self ring-outs.

Final parameters: [`results/smart-v3-parameters.json`](results/smart-v3-parameters.json).

## Results (practice rules: 0.5 m radius, 30 s single bouts, both sides)

Seeds 301–306 were never used for training or selection.

| Fighter vs kit opponents (36 bouts) | W | L | D | Net |
| --- | --- | --- | --- | --- |
| **smart-v3** | **7** | 3 | 26 | **+4** |
| rookie-starter (kit) | 3 | 5 | 28 | −2 |
| trained-v1 (kit CPU tutorial) | 0 | 6 | 30 | −6 |

Opponents: Alpha Walking *pressure*, Velstand *counter*, Alpha Walking *chase*.

Head-to-head vs other sumo fighters (seeds 401–406, 12 bouts each):

| smart-v3 vs | W | L | D |
| --- | --- | --- | --- |
| rookie-starter | 0 | 0 | 12 |
| my-first-sumo | 1 | 0 | 11 |
| trained-v1 | 1 | 3 | 8 |

Most bouts end in a timeout draw; against other sumo fighters smart-v3 is not
clearly stronger. Raw reports: [`results/evaluations.json`](results/evaluations.json).

## What we tried during the day

1. Kit CPU tutorial (5 parameters, one opponent): held-out 0 W / 1 L / 9 D (start
   point: 0 W / 0 L / 10 D), no gain.
2. Smart commander, untrained: more losses (1 W / 7 L).
3. Smart commander, 9-parameter search against 3 opponents, fitness =
   (wins − losses) / bouts: aggressive settings gave 3 W but 9 L.
4. Same search started from the tutorial's tactics, 4 training seeds, 8
   generations × 16 candidates (24 bouts each, ~26 min on 8 CPU cores):
   **smart-v3**, held-out 5 W / 0 L / 19 D, then confirmed on fresh seeds (table above).

Walker weights were never changed; referee, physics and observation contract
are untouched.

## Reproduce

```sh
git clone --branch v0.2.0 https://github.com/picsoung/duckfight-sumo.git
cd duckfight-sumo && uv sync --locked && uv run duckfight fetch-baselines
cp ../fighter/smart_fighter.py ../fighter/train_smart.py examples/
uv run python -m examples.train_smart --safe-start --generations 8 --population 16 \
  --workers 8 --train-seeds 1 2 3 4 --test-seeds 201 202 203 204 --seed 23 --output runs/smart-v3
uv run duckfight validate runs/smart-v3/best.onnx
uv run duckfight evaluate --a runs/smart-v3/best.onnx --b policies/velstand.onnx \
  --b-strategy counter --radius 0.5 --time-limit 30 --seeds 301 302 303 304 305 306 --output eval.json
```

Rebuild the exact ONNX from its parameters:
`uv run python -m examples.smart_fighter --params ../fighter/results/smart-v3-parameters.json --output policies/smart-v3.onnx`

Environment: Linux x86_64, Python 3.12.16, MuJoCo 3.10.0, ONNX Runtime 1.24.4,
kit v0.2.0 (commit 14c0860).
