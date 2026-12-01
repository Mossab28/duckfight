"""Benchmark fighters against every policy the kit ships, with every scripted tactic.

Kit opponents: alpha_walking and velstand x {pressure, counter, chase, retreat, idle},
plus examples/baselines rookie-starter. Both sides per seed (kit ``evaluate``),
ring radius 0.5 m (exhibition) and 1.0 m (practice UI), 30 s, timeout = draw.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sumo_env  # noqa: E402,F401  (single-thread onnxruntime sessions)
from duckfight.config import Rules, robot_directory  # noqa: E402
from duckfight.evaluation import evaluate  # noqa: E402
from duckfight.policy import PolicySpec  # noqa: E402
from sumo_env import POLICIES  # noqa: E402

TACTICS = ["pressure", "counter", "chase", "retreat", "idle"]
KIT = [(w, t) for w in ("alpha_walking.onnx", "velstand.onnx") for t in TACTICS] + [("rookie-starter.onnx", "file")]


def one(job):
    fighter, opp, tactic, seeds, radius = job
    rules = Rules(radius=radius, time_limit=30.0, max_rounds=1, wins_to_take_match=1)
    r = evaluate(robot_directory(), (PolicySpec(str(fighter)), PolicySpec(str(POLICIES / opp), tactic)), rules, seeds)
    return {"fighter": Path(fighter).stem, "opponent": f"{Path(opp).stem}:{tactic}", "radius": radius,
            "W": r["wins"][0], "L": r["wins"][1], "D": r["draws"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fighters", nargs="+", type=Path)
    p.add_argument("--seeds", default="301-306")
    p.add_argument("--radii", default="0.5,1.0")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    radii = [float(x) for x in a.radii.split(",")]
    jobs = [(f.resolve(), o, t, seeds, r) for f in a.fighters for r in radii for o, t in KIT]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    for f in a.fighters:
        for r in radii:
            sub = [x for x in rows if x["fighter"] == f.stem and x["radius"] == r]
            W, L, D = (sum(x[k] for x in sub) for k in "WLD")
            beaten = sum(x["W"] > x["L"] for x in sub)
            lost = [x["opponent"] for x in sub if x["L"] >= x["W"] and x["L"] > 0]
            print(f"{f.stem:22s} r={r}: W{W} L{L} D{D} net {W - L:+d} | beats {beaten}/{len(sub)} | not beaten: {lost}")
            for x in sub:
                print(f"    {x['opponent']:26s} W{x['W']:3d} L{x['L']:3d} D{x['D']:3d}")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
