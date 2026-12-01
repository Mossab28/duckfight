"""Play a matched league and compare every bout with a saved reference."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from meta_env import LEAGUE, POLICIES, PolicySpec, Rules, evaluate, robot_directory


def matchup(candidate, rules, seeds, entry):
    filename, tactic = entry
    report = evaluate(
        robot_directory(),
        (PolicySpec(str(candidate)), PolicySpec(str(POLICIES / filename), tactic)),
        rules,
        seeds,
    )
    opponent = f"{Path(filename).stem}:{tactic}"
    bouts = []
    for bout in report["bouts"]:
        reason = bout["reason"]
        outcome = {None: "D", 0: "W", 1: "L"}[bout["winner"]]
        bouts.append(
            {
                "opponent": opponent,
                "seed": bout["seed"],
                "physics_seed": bout["physics_seed"],
                "side": bout["entrants_by_side"].index(0),
                "elapsed": bout["elapsed"],
                "reason": reason,
                "outcome": "V" if reason == "simulation_fault" else outcome,
            }
        )
    signature = {
        key: report[key]
        for key in ("engine", "implementation_sha256", "model_sha256", "runtime")
    }
    return bouts, signature, [p["sha256"] for p in report["policies"]]


def paired(before, after):
    """Reject accidental comparisons across different physics, matchups or seed sets."""
    for key in ("signature", "rules", "opponent_hashes"):
        if before[key] != after[key]:
            raise ValueError(f"Incompatible {key}")

    def outcomes(report):
        bouts = report["bouts"]
        result = {
            (b["opponent"], b["seed"], b["physics_seed"], b["side"]): b["outcome"]
            for b in bouts
        }
        if len(result) != len(bouts):
            raise ValueError("Duplicate bout")
        return result

    old, new = outcomes(before), outcomes(after)
    if old.keys() != new.keys():
        raise ValueError("Differing bout keys")
    changes = Counter(f"{old[k]}->{new[k]}" for k in old)
    return {
        "baseline_sha256": before["sha256"],
        "transitions": dict(sorted(changes.items())),
        "rescued_losses": changes["L->D"] + changes["L->W"],
        "new_losses": changes["D->L"] + changes["W->L"],
        "lost_wins": changes["W->D"] + changes["W->L"],
        "converted_draws": changes["D->W"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, help="Paired report from this script")
    parser.add_argument("--seeds", default="451,452,453")
    parser.add_argument("--jobs", default=3, type=int)
    parser.add_argument("--time-limit", default=30.0, type=float)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    seeds = [int(s) for s in args.seeds.split(",")]
    rules = Rules(
        radius=0.5, time_limit=args.time_limit, max_rounds=1, wins_to_take_match=1
    )
    out = {
        "name": args.candidate.stem,
        "seeds": seeds,
        "rules": rules.to_dict(),
        "bouts": [],
        "opponent_hashes": {},
    }
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for bouts, signature, hashes in pool.map(
            matchup, repeat(args.candidate), repeat(rules), repeat(seeds), LEAGUE
        ):
            if (
                out.setdefault("signature", signature) != signature
                or out.setdefault("sha256", hashes[0]) != hashes[0]
            ):
                raise ValueError("Engine or candidate changed during the evaluation")
            opponent = bouts[0]["opponent"]
            out["opponent_hashes"][opponent] = hashes[1]
            out["bouts"].extend(bouts)
            print(opponent, dict(Counter(b["outcome"] for b in bouts)), flush=True)
    out["totals"] = dict(Counter(b["outcome"] for b in out["bouts"]))
    if args.baseline:
        out["paired"] = paired(json.loads(args.baseline.read_text()), out)
        print(out["paired"])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(args.candidate.name, out["totals"], args.output)


if __name__ == "__main__":
    main()
