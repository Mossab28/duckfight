"""Evaluate one or more autonomous policies against the frozen opponent league."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meta_env import LEAGUE, POLICIES, PolicySpec, Rules, evaluate, robot_directory


def parse_candidate(value: str):
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must be NAME=PATH")
    name, path = value.split("=", 1)
    return name, Path(path)


def main(args):
    seeds = [int(value) for value in args.seeds.split(",") if value]
    rules = Rules(
        radius=args.radius,
        time_limit=args.time_limit,
        max_rounds=1,
        wins_to_take_match=1,
    )
    output = {
        "seeds": seeds,
        "rules": rules.to_dict(),
        "candidates": {},
    }
    for name, candidate in args.candidate:
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        candidate_result = {
            "totals": {"wins": 0, "losses": 0, "draws": 0, "voids": 0},
            "matchups": {},
        }
        for filename, tactic in LEAGUE:
            opponent = POLICIES / filename
            report = evaluate(
                robot_directory(),
                (PolicySpec(str(candidate)), PolicySpec(str(opponent), tactic)),
                rules,
                seeds,
            )
            wins, losses = report["wins"]
            draws, voids = report["draws"], report["voids"]
            key = f"{Path(filename).stem}:{tactic}"
            candidate_result["matchups"][key] = {
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "voids": voids,
                "contact_bouts": report["contact_bouts"],
            }
            totals = candidate_result["totals"]
            totals["wins"] += wins
            totals["losses"] += losses
            totals["draws"] += draws
            totals["voids"] += voids
            print(f"{name:14s} vs {key:24s}: {wins}W/{losses}L/{draws}D")
        output["candidates"][name] = candidate_result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", action="append", type=parse_candidate, required=True
    )
    parser.add_argument("--seeds", default="301,302,303,304,305,306")
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument(
        "--output", type=Path, default=Path("meta_policy/results/evaluation.json")
    )
    main(parser.parse_args())
