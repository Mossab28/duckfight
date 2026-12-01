"""Paired tournament series for a frozen candidate against the three shipped ONNXs."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from meta_env import (  # sets the kit import path
    KIT,
    PROJECT_ROOT,
    PolicySpec,
    Rules,
    robot_directory,
)

# isort: split
from duckfight.match import play_match, round_seed

REVISION = "14c08608d6d3b361f910a9c4388375c18cce85f6"
RULES_HASH = "da636918ed1b33288e63d2d33f0488e83bdaa55862566eb3190c9762185b138e"
RULES = Rules(
    radius=0.5,
    time_limit=30.0,
    settle=0,
    ringout_grace=0.1,
    spawn_fraction=0.5,
    wins_to_take_match=2,
    max_rounds=5,
)
SEEDS = (781, 782, 783, 784)
DEFAULT_CANDIDATE = PROJECT_ROOT / "ppo/candidates/ppo-v3-ck1.onnx"
DEFAULT_SHA256 = "172d7e5ef7cfd88e396cfc6d1bf1d11e339f2c74cc24703dbc79fa8e38e683f2"
OPPONENTS = {
    "alpha-pressure": (
        KIT / "src/duckfight/assets/baselines/alpha_walking.onnx",
        "pressure",
        "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c",
    ),
    "velstand-counter": (
        KIT / "src/duckfight/assets/baselines/velstand.onnx",
        "counter",
        "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
    ),
    "rookie-starter": (
        KIT / "examples/baselines/rookie-starter.onnx",
        "file",
        "3e5bbe562c54a2a191c090f9e5af6ee816cce5b3f291d261777ae994f9e38733",
    ),
}


def play(opponent, candidate_side, seed, rules, candidate, policies):
    entrants = [candidate, opponent]
    if candidate_side == 1:
        entrants.reverse()
    specs = tuple(
        PolicySpec(str(policies[key][0]), policies[key][1]) for key in entrants
    )
    with TemporaryDirectory() as temp:
        report = play_match(robot_directory(), specs, rules, seed, Path(temp) / "match")
    if report["status"] not in ("draw", "finished"):
        raise RuntimeError(f"Unexpected match status: {report['status']}")
    for key, policy in zip(entrants, report["policies"], strict=True):
        if policy["sha256"] != policies[key][2]:
            raise RuntimeError(f"Unexpected policy digest: {key}")
    rounds = []
    for item in report["rounds"]:
        if item["reason"] in ("policy_fault", "simulation_fault"):
            raise RuntimeError(f"Fault: {item['reason']} ({opponent}, {seed})")
        rounds.append(
            {
                "number": item["number"],
                "seed": item["seed"],
                "candidate_side": "AB"[item["entrants_by_side"].index(candidate_side)],
                "winner": None if item["winner"] is None else entrants[item["winner"]],
                "reason": item["reason"],
                "elapsed_s": round(item["elapsed"], 3),
                "first_contact_s": item["metrics"]["first_contact_s"],
                "contact_s": item["metrics"]["contact_seconds"],
            }
        )
    shared = {
        key: report[key]
        for key in (
            "version",
            "engine",
            "runtime",
            "model_sha256",
            "implementation_sha256",
        )
    }
    return {
        "match_seed": seed,
        "candidate_starting_side": "AB"[candidate_side],
        "winner": None if report["winner"] is None else entrants[report["winner"]],
        "score_candidate_opponent": [
            report["score"][candidate_side],
            report["score"][1 - candidate_side],
        ],
        "rounds": rounds,
    }, shared


def run_series(job, *, candidate, policies):
    opponent, seed, side = job
    series, runtime = play(opponent, side, seed, RULES, candidate, policies)
    tiebreak = None
    if series["winner"] is None:
        tiebreak_rules = replace(RULES, max_rounds=1, wins_to_take_match=1)
        tiebreak, tiebreak_runtime = play(
            opponent, 1 - side, round_seed(seed, 5), tiebreak_rules, candidate, policies
        )
        if tiebreak_runtime != runtime:
            raise RuntimeError("Runner changed between series and tiebreak")
    return {"opponent": opponent, "series": series, "tiebreak": tiebreak}, runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument(
        "--candidate-sha256", help="Expected digest for an alternate candidate"
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    candidate_path = args.candidate.resolve()
    candidate = candidate_path.stem
    if candidate in OPPONENTS:
        parser.error("Candidate name collides with an opponent")
    digest = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    if candidate_path == DEFAULT_CANDIDATE.resolve() and digest != DEFAULT_SHA256:
        parser.error("Default PPO candidate hash changed")
    if args.candidate_sha256 and digest != args.candidate_sha256:
        parser.error("Candidate hash differs from --candidate-sha256")
    policies = {candidate: (candidate_path, "file", digest), **OPPONENTS}
    implementation = [
        "config.py",
        "scene.py",
        "engine.py",
        "referee.py",
        "policy.py",
        "match.py",
        "vendor/actuator.py",
    ]
    sources = [f"src/duckfight/{name}" for name in implementation]
    sources += [path.relative_to(KIT).as_posix() for path, _, _ in OPPONENTS.values()]
    for name in sources:
        official = subprocess.check_output(
            ["git", "-C", str(KIT), "show", f"{REVISION}:{name}"]
        )
        if official != (KIT / name).read_bytes():
            raise RuntimeError(f"{name} differs from upstream commit")
    for name, (path, _, expected) in policies.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected policy digest: {name}")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        run = partial(run_series, candidate=candidate, policies=policies)
        results = list(pool.map(run, product(OPPONENTS, args.seeds, (0, 1))))
    runtime = results[0][1]
    if any(other != runtime for _, other in results):
        raise RuntimeError("Runner changed across matches")
    rows = [row for row, _ in results]
    totals = {}
    for name in OPPONENTS:
        outcomes = {None: "draw", candidate: "win", name: "loss"}
        counts = {
            stage: Counter(win=0, loss=0, draw=0)
            for stage in (
                "series_before_tiebreak",
                "after_extra_bout_before_coin",
                "regulation_bouts",
            )
        }
        for row in (item for item in rows if item["opponent"] == name):
            series = row["series"]
            counts["series_before_tiebreak"][outcomes[series["winner"]]] += 1
            last_match = row["tiebreak"] or series
            counts["after_extra_bout_before_coin"][outcomes[last_match["winner"]]] += 1
            counts["regulation_bouts"].update(
                outcomes[item["winner"]] for item in series["rounds"]
            )
        totals[name] = counts
    report = {
        "upstream_commit": REVISION,
        "event_rules_hash": RULES_HASH,
        "event_rules_url": "https://duckfight.club/api/club/public/events",
        "rules": RULES.to_dict(),
        "series_seeds": args.seeds,
        "tiebreak": "For a drawn series, reverse starting sides and use round_seed(series_seed, 5) "
        "as the new single-match seed. No coin is tossed.",
        "policies": {
            key: {"file": val[0].name, "strategy": val[1], "sha256": val[2]}
            for key, val in policies.items()
        },
        "runtime": runtime,
        "totals": totals,
        "matches": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
