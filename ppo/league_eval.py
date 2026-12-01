"""Evaluate fighters against the whole opponent league with the kit's own evaluator.

Every bout is played on both sides (kit ``evaluate``), 0.5 m ring, 30 s.
Seed sets:  selection/regression 301-306 (already used for smart-v3),
            sealed final test 601-610 (only for the final comparison, never for selection).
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

from sumo_env import LEAGUE, POLICIES  # noqa: E402


def one(job):
    fighter, opp, tactic, seeds = job
    rules = Rules(radius=0.5, time_limit=30.0, max_rounds=1, wins_to_take_match=1)
    r = evaluate(robot_directory(), (PolicySpec(str(fighter)), PolicySpec(str(POLICIES / opp), tactic)), rules, seeds)
    return {
        "fighter": Path(fighter).stem,
        "opponent": f"{Path(opp).stem}:{tactic}",
        "W": r["wins"][0], "L": r["wins"][1], "D": r["draws"], "V": r["voids"],
        "faults": sum(b["reason"] == "policy_fault" for b in r["bouts"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fighters", nargs="+", type=Path)
    p.add_argument("--seeds", default="301-306")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    jobs = [(f.resolve(), opp, tactic, seeds) for f in a.fighters for opp, tactic in LEAGUE
            if Path(opp).stem != f.stem]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, jobs))
    totals = {}
    for row in rows:
        print(f'{row["fighter"]:>16} vs {row["opponent"]:<26} W{row["W"]:>3} L{row["L"]:>3} D{row["D"]:>3} V{row["V"]} F{row["faults"]}')
        t = totals.setdefault(row["fighter"], [0, 0, 0])
        t[0] += row["W"]; t[1] += row["L"]; t[2] += row["D"]
    for name, (w, l, d) in totals.items():
        print(f"TOTAL {name}: W{w} L{l} D{d} net {w - l:+d}")
    if a.out:
        a.out.write_text(json.dumps({"seeds": seeds, "rows": rows, "totals": totals}, indent=1))


if __name__ == "__main__":
    main()
