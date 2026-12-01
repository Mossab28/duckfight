"""Cross-entropy search over the smart commander's nine parameters.

Every candidate is the exact self-contained ONNX the referee runs and is scored
against several opponents, both sides, on training seeds only. Held-out seeds
are evaluated after selection and never pick the checkpoint.
Fitness = (wins - losses) / bouts, contact rate breaks ties.
"""

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from duckfight.config import Rules, robot_directory
from duckfight.evaluation import evaluate
from duckfight.policy import PolicySpec
from examples.smart_fighter import HIGH, LOW, NAMES, START, compose, parameters

# Start from the trained-v1 tactics with the new behaviours switched off.
SAFE_START = np.array([0.463, 2.07, 0.4, 0.124, 0.408, 0.0, 0.0, 0.463, 0.1])

OPPONENTS = [
    ("policies/alpha_walking.onnx", "pressure"),
    ("policies/velstand.onnx", "counter"),
    ("policies/alpha_walking.onnx", "chase"),
]


def run(job):
    path, opp, strategy, rules, seeds = job
    r = evaluate(robot_directory(), (PolicySpec(path), PolicySpec(opp, strategy)), Rules(**rules), seeds)
    faults = sum(b["reason"] == "policy_fault" for b in r["bouts"])
    return dict(
        wins=r["wins"][0], losses=r["wins"][1], draws=r["draws"], voids=r["voids"],
        faults=faults, bouts=len(r["bouts"]), contact=r["contact_bouts"],
    )


def total(parts):
    t = {k: sum(p[k] for p in parts) for k in parts[0]}
    t["per_opponent"] = parts
    return t


def fitness(t):
    if t["voids"] or t["faults"]:
        return (-1.0, 0.0)
    return ((t["wins"] - t["losses"]) / t["bouts"], t["contact"] / t["bouts"])


def score(pool, path, rules, seeds):
    futs = [pool.submit(run, (str(path), str(Path(o).resolve()), s, rules, seeds)) for o, s in OPPONENTS]
    return futs


def main(a):
    rules = asdict(Rules(radius=a.radius, time_limit=a.time_limit, max_rounds=1, wins_to_take_match=1))
    walker = Path(a.walker).resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    cand = a.output / "candidates"
    cand.mkdir()
    rng = np.random.default_rng(a.seed)
    mean = SAFE_START.copy() if a.safe_start else START.copy()
    std = (HIGH - LOW) * (0.15 if a.safe_start else 0.3)
    best, history, t0 = None, [], time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for g in range(a.generations):
            pop = np.clip(rng.normal(mean, std, (a.population, len(NAMES))), LOW, HIGH)
            pop[0] = mean if best is None else best["values"]
            jobs = []
            for i, v in enumerate(pop):
                path = (cand / f"g{g:02d}-{i:02d}.onnx").resolve()
                compose(walker, path, **parameters(v))
                jobs.append((v, path, score(pool, path, rules, a.train_seeds)))
            records = []
            for v, path, futs in jobs:
                t = total([f.result() for f in futs])
                records.append(dict(values=v, path=path, train=t, fitness=fitness(t)))
            records.sort(key=lambda r: r["fitness"], reverse=True)
            if best is None or records[0]["fitness"] > best["fitness"]:
                best = records[0]
            elite = np.array([r["values"] for r in records[: max(2, a.population // 4)]])
            mean = elite.mean(0)
            std = np.maximum(elite.std(0), (HIGH - LOW) * 0.05)
            rec = dict(generation=g, best_fitness=best["fitness"], gen_best=records[0]["fitness"],
                       best_train=best["train"]["wins"], wall=round(time.monotonic() - t0, 1))
            history.append(rec)
            print(json.dumps(rec), flush=True)
        shutil.copy(best["path"], a.output / "best.onnx")
        held = total([f.result() for f in score(pool, (a.output / "best.onnx").resolve(), rules, a.test_seeds)])
    out = dict(
        method="cross_entropy_search_smart_commander",
        learned="nine commander parameters; walker weights frozen",
        rules=rules, train_seeds=a.train_seeds, held_out_test_seeds=a.test_seeds,
        opponents=OPPONENTS, population=a.population, generations=a.generations,
        best_parameters=parameters(best["values"]), best_training=best["train"],
        best_held_out=held, history=history, wall_seconds=round(time.monotonic() - t0, 1),
    )
    for r in (out["best_training"], out["best_held_out"]):
        r.pop("per_opponent_paths", None)
    (a.output / "parameters.json").write_text(json.dumps(parameters(best["values"]), indent=2))
    (a.output / "training.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"best": str(a.output / "best.onnx"), "held_out": {k: held[k] for k in
                      ("wins", "losses", "draws", "voids", "faults", "bouts")}}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--walker", default="policies/alpha_walking.onnx")
    p.add_argument("--radius", type=float, default=0.5)
    p.add_argument("--time-limit", type=float, default=30)
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--population", type=int, default=12)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--train-seeds", nargs="+", type=int, default=[1, 2])
    p.add_argument("--test-seeds", nargs="+", type=int, default=[201, 202, 203, 204])
    p.add_argument("--safe-start", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
