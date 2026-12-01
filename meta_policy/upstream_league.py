"""Play the three shipped ONNX files and the participant guide's published fighters."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from meta_env import KIT, PolicySpec, Rules, evaluate, robot_directory

REVISION = "14c08608d6d3b361f910a9c4388375c18cce85f6"
BASELINES = (
    ("alpha-pressure", "src/duckfight/assets/baselines/alpha_walking.onnx", "pressure"),
    ("velstand-counter", "src/duckfight/assets/baselines/velstand.onnx", "counter"),
    ("rookie-starter", "examples/baselines/rookie-starter.onnx", "file"),
)
EXAMPLES = {
    "default-example": {},
    "hackathon-example": {
        "speed": 0.4,
        "turn_gain": 2,
        "turn_limit": 0.8,
        "edge_margin": 0.16,
        "alignment_floor": 0,
    },
    "cpu-pilot": {
        "speed": 0.5087810460222237,
        "turn_gain": 2.374731358568064,
        "turn_limit": 0.8505988395189914,
        "edge_margin": 0.06975472558575695,
        "alignment_floor": 0,
    },
}


def original(path):
    return subprocess.check_output(
        ["git", "-C", str(KIT), "show", f"{REVISION}:{path}"]
    )


def opponents(folder):
    entries = []
    for label, relative, tactic in BASELINES:
        path = KIT / relative
        if path.read_bytes() != original(relative):
            raise ValueError(f"{path} differs from upstream {REVISION}")
        entries.append((label, path, tactic))
    composer = folder / "make_fighter.py"
    composer.write_bytes(original("examples/make_fighter.py"))
    for label, params in EXAMPLES.items():
        target = folder / f"{label}.onnx"
        flags = [
            v
            for k, value in params.items()
            for v in ("--" + k.replace("_", "-"), str(value))
        ]
        subprocess.run(
            [
                sys.executable,
                str(composer),
                "--walker",
                str(entries[0][1]),
                "--output",
                str(target),
                *flags,
            ],
            check=True,
        )
        entries.append((label, target, "file"))
    return entries


def play(job):
    candidate, radius, opponent, seeds = job
    label, path, tactic = opponent
    report = evaluate(
        robot_directory(),
        (PolicySpec(str(candidate)), PolicySpec(str(path), tactic)),
        Rules(radius=radius, time_limit=30.0, max_rounds=1, wins_to_take_match=1),
        seeds,
    )
    keys = [(b["seed"], b["entrants_by_side"].index(0)) for b in report["bouts"]]
    if sorted(keys) != sorted(product(seeds, (0, 1))):
        raise RuntimeError("Incomplete paired evaluation")
    if any(
        b["reason"] in ("policy_fault", "simulation_fault") for b in report["bouts"]
    ):
        raise RuntimeError(
            f"Fault evaluating {candidate.name} vs {label} at {radius} m"
        )
    return {
        "candidate": candidate.stem,
        "opponent": label,
        "radius": radius,
        "report": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--radii", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--opponents", nargs="+", choices=[*(x[0] for x in BASELINES), *EXAMPLES]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or len({p.stem for p in args.candidate}) != len(
        args.candidate
    ):
        parser.error("Use a new report and distinct candidate names")
    candidate_hashes = {
        p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.candidate
    }
    engine_hash = hashlib.sha256(
        b"".join(
            original("src/duckfight/" + name)
            for name in (
                "engine.py",
                "policy.py",
                "scene.py",
                "referee.py",
                "config.py",
                "vendor/actuator.py",
                "evaluation.py",
            )
        )
    ).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".upstream-") as temp:
        lineup = [
            entry
            for entry in opponents(Path(temp))
            if not args.opponents or entry[0] in args.opponents
        ]
        checked = {
            label: hashlib.sha256(path.read_bytes()).hexdigest()
            for label, path, _ in lineup
        }
        jobs = [
            (p, r, o, args.seeds)
            for p, r, o in product(args.candidate, args.radii, lineup)
        ]
        partial = args.output.with_suffix(".partial.jsonl")
        # A long league should retain completed matches when one worker fails.
        completed = []
        if partial.is_file():
            completed = [json.loads(line) for line in partial.read_text().splitlines()]

        def verify(entry):
            report = entry["report"]
            if (
                report["seeds"] != args.seeds
                or report["rules"]["radius"] != entry["radius"]
            ):
                raise ValueError(f"Incompatible partial report {partial}")
            if report["implementation_sha256"] != engine_hash:
                raise ValueError(f"Evaluator differs from upstream {REVISION}")
            if report["policies"][0]["sha256"] != candidate_hashes[entry["candidate"]]:
                raise ValueError("Candidate changed during evaluation")
            if report["policies"][1]["sha256"] != checked[entry["opponent"]]:
                raise ValueError("Opponent changed during evaluation")

        previous = {}
        for entry in completed:
            verify(entry)
            previous[entry["candidate"], entry["radius"], entry["opponent"]] = entry
        job_keys = [(p.stem, r, o[0]) for p, r, o, _ in jobs]
        if not previous.keys() <= set(job_keys):
            raise ValueError(f"Incompatible lineup in {partial}")
        with (
            ProcessPoolExecutor(max_workers=args.jobs) as pool,
            partial.open("a") as log,
        ):
            pending = [
                pool.submit(play, job)
                for key, job in zip(job_keys, jobs, strict=True)
                if key not in previous
            ]
            for future in as_completed(pending):
                entry = future.result()
                verify(entry)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                previous[entry["candidate"], entry["radius"], entry["opponent"]] = entry
                report = entry["report"]
                print(
                    entry["candidate"],
                    entry["radius"],
                    entry["opponent"],
                    report["wins"],
                    report["draws"],
                    flush=True,
                )
        results = [previous[key] for key in job_keys]
    with args.output.open("x") as output:
        json.dump(
            {"upstream_revision": REVISION, "opponents": checked, "matchups": results},
            output,
            indent=2,
        )
        output.write("\n")
    partial.unlink()


if __name__ == "__main__":
    main()
