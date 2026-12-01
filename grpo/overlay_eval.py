"""Hand-written tactical overlays on top of a trained commander, screened in SumoEnv.

The PPO commander outputs [forward, lateral, turn]; an overlay edits that command when a
situation is detected from the same 72-wide observation the exported graph sees:

* ``angle``: close, face to face, little relative motion (a stalemate). Slide sideways
  toward the ring centre while turning to keep facing the opponent, to find a better
  pushing angle (what velstand's counter tactic does). Risk: losing ground while turning.
* ``open``: the opponent is tilted or near the edge and in front of us: full forward,
  turn toward it. Simple, but only fires when an opening already exists.

Deterministic (policy mean), every bout on both sides, kit league by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "ppo"):
    if (candidate / "sumo_env.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

PARAMS = dict(
    near=0.22,        # m, centre-to-centre distance for a clinch
    face_cos=-0.8,    # heading cos below this: facing each other
    bearing=0.35,     # rad, opponent roughly in front
    still=0.12,       # m/s, relative speed below this: stalemate
    slide=0.18,       # lateral command added in a stalemate
    turn_gain=1.5,    # turn toward the opponent while sliding
    tilt=0.85,        # opponent upright below this: it is tilting
    edge=0.12,        # m, opponent within this of the line
    reach=0.35,       # m, opening only if the opponent is this close
)


def situation(obs):
    p = obs[61:63]
    d = float(np.hypot(*p))
    bearing = math.atan2(p[1], p[0])
    relv = float(np.hypot(*obs[63:65]))
    to_c = obs[67:69]
    radius = float(obs[69] + np.hypot(*to_c))
    opp_margin = radius - float(np.hypot(*(p - to_c)))
    return d, bearing, relv, to_c, opp_margin, float(obs[66]), float(obs[71])


def overlay(cmd, obs, mode, P=PARAMS):
    cmd = cmd.copy()
    d, bearing, relv, to_c, opp_margin, head_cos, upright = situation(obs)
    fired = None
    if "open" in mode and d < P["reach"] and abs(bearing) < P["bearing"] and (
        upright < P["tilt"] or opp_margin < P["edge"]
    ):
        cmd[0] = 0.6
        cmd[2] = float(np.clip(P["turn_gain"] * bearing, -1.2, 1.2))
        fired = "open"
    elif "angle" in mode and d < P["near"] and head_cos < P["face_cos"] and abs(bearing) < P["bearing"] and relv < P["still"]:
        side = 1.0 if to_c[1] >= 0 else -1.0  # slide toward the ring centre side
        cmd[1] = float(np.clip(cmd[1] + side * P["slide"], -0.3, 0.3))
        cmd[2] = float(np.clip(P["turn_gain"] * bearing, -1.2, 1.2))
        fired = "angle"
    return cmd, fired


def bout(job):
    ckpt, mode, opp, seed, side, radius = job
    import torch
    from sumo_env import SumoEnv, features, ACT_LOW, ACT_HIGH, LEAGUE
    from train_ppo import np_mean

    state = torch.load(ckpt, map_location="cpu")["actor"]
    weights = [state[k].numpy() for k in ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias")]
    env = SumoEnv(radius=radius, league=[LEAGUE[opp]])
    env.reset(seed=seed, opponent=0, side=side)
    done, fires, info = False, {"open": 0, "angle": 0}, {}
    while not done:
        obs = env._obs()
        raw = np_mean(weights, features(obs, None))
        cmd = ACT_LOW + (np.tanh(raw) + 1) * 0.5 * (ACT_HIGH - ACT_LOW)
        cmd, fired = overlay(cmd, obs, mode)
        if fired:
            fires[fired] += 1
        z = np.clip(2 * (cmd - ACT_LOW) / (ACT_HIGH - ACT_LOW) - 1, -0.999999, 0.999999)
        _, _, done, info = env.step(np.arctanh(z))
    return mode, opp, info["result"], fires


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--modes", default="base,angle,open,angle+open")
    p.add_argument("--seeds", default="301-306")
    p.add_argument("--radius", type=float, default=0.5)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from sumo_env import LEAGUE

    lo, hi = map(int, a.seeds.split("-"))
    modes = a.modes.split(",")
    jobs = [(str(a.ckpt.resolve()), m, o, s, side, a.radius)
            for m in modes for o in range(len(LEAGUE)) for s in range(lo, hi + 1) for side in (0, 1)]
    table = {m: {} for m in modes}
    fires = {m: {"open": 0, "angle": 0} for m in modes}
    with ProcessPoolExecutor(a.jobs) as pool:
        for mode, opp, res, f in pool.map(bout, jobs, chunksize=2):
            name = f"{Path(LEAGUE[opp][0]).stem}:{LEAGUE[opp][1]}"
            row = table[mode].setdefault(name, [0, 0, 0])
            row[{1: 0, -1: 1, 0: 2}[res]] += 1
            for k in f:
                fires[mode][k] += f[k]
    for m in modes:
        W = sum(r[0] for r in table[m].values()); L = sum(r[1] for r in table[m].values()); D = sum(r[2] for r in table[m].values())
        print(f"{m:>12}: W{W} L{L} D{D} net {W - L:+d}   overlay steps {fires[m]}")
        print("              " + "  ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in table[m].items()))
    if a.out:
        a.out.write_text(json.dumps({"radius": a.radius, "seeds": a.seeds, "params": PARAMS, "table": table, "fires": fires}, indent=1))


if __name__ == "__main__":
    main()
