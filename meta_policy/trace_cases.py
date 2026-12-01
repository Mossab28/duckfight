"""Replay a fixed ONNX, record outcome landmarks and branch from identical states."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from duckfight.match import round_seed
from meta_env import LEAGUE, CounterfactualDuel, PolicySpec, load_policy


def radial_velocity(env, side):
    robot = env.arena.robots[side]
    data = env.duel.data
    address = env.duel.model.jnt_dofadr[
        env.duel.model.joint(robot.prefix + "trunk_base_freejoint").id
    ]
    xy = data.qpos[robot.free : robot.free + 2]
    return float(xy @ data.qvel[address : address + 2] / max(1e-6, np.linalg.norm(xy)))


def describe(env, recent_contact):
    obs = env.observation()
    opponent_margin = env.rules.radius - env.radii()[1]
    return {
        "t": round(env.elapsed, 3),
        "margin": round(float(obs[69]), 4),
        "opp_margin": round(opponent_margin, 4),
        "radial_v": round(radial_velocity(env, env.side), 4),
        "opp_radial_v": round(radial_velocity(env, 1 - env.side), 4),
        "upright": round(float(-obs[5]), 3),
        "opp_upright": round(float(obs[71]), 3),
        "centre_forward_cos": round(
            float(obs[67] / max(1e-6, np.linalg.norm(obs[67:69]))), 3
        ),
        "contact_last_200ms": bool(recent_contact),
        "separation": round(float(np.linalg.norm(obs[61:63])), 3),
    }


def situation(s):
    if s["margin"] < 0.12 and (s["radial_v"] > 0.025 or s["margin"] < 0.06):
        return "edge_risk"
    if s["margin"] > 0.12 and s["opp_margin"] < 0.10 and s["opp_radial_v"] > 0.025:
        return "push_opportunity"
    return "uncertain"


def verdict_name(verdict, side):
    if verdict.reason in {"simulation_fault", "policy_fault"}:
        raise RuntimeError(verdict.reason)
    if verdict.winner is None:
        return "D"
    return "W" if verdict.winner == side else "L"


def probe(env, snapshot, baseline, mode, duration=0.8):
    """Intervene for 0.8 s, then play the original ONNX to the official verdict."""
    env.restore(snapshot)
    for frame in range(1600):
        intervene = frame < round(duration / 0.02) and mode != "baseline"
        env.duel.policies[env.side] = env.me if intervene else baseline
        if intervene:
            obs = env.observation()
            direction = obs[67:69] if mode == "center" else obs[61:63]
            x, y = direction / max(1e-6, np.linalg.norm(direction))
            env.me.command[:] = [
                np.clip(0.43 * x, -0.22, 0.43),
                0.18 * y,
                np.clip(2 * np.arctan2(y, x), -1.0, 1.0),
            ]
        verdict, env.elapsed, _ = env.duel.step(env.elapsed)
        if verdict:
            return {
                "result": verdict_name(verdict, env.side),
                "elapsed": round(env.elapsed, 3),
            }
    raise RuntimeError("bout exceeded its time limit")


def replay(seed, side, index, env, baseline):
    env.reset(round_seed(seed, 0), index, side)
    env.duel.policies[side] = baseline
    samples, visits = [], {}
    recent = deque(maxlen=6)
    frame = last_contacts = 0
    while True:
        if frame % 10 == 0:
            sample = describe(env, env.duel.contact_ticks > last_contacts)
            samples.append(sample)
            group = situation(sample)
            visits.setdefault(group, sample)
            last_contacts = env.duel.contact_ticks
        if frame % 25 == 0:
            recent.append((env.elapsed, env.snapshot()))
        verdict, env.elapsed, _ = env.duel.step(env.elapsed)
        if verdict:
            break
        frame += 1
    end = env.elapsed
    outcome = verdict_name(verdict, side)
    row = {
        "seed": seed,
        "side": side,
        "opponent": ":".join(LEAGUE[index]),
        "result": outcome,
        "elapsed": round(end, 3),
        "reason": verdict.reason,
        "first_visit": visits,
        "landmarks": {
            str(lag): min(samples, key=lambda s: abs(s["t"] - (end - lag)))
            for lag in (2, 1, 0.4)
        },
        "at_6s": next((s for s in samples if s["t"] == 6.0), None),
    }
    if outcome != "D" or (seed == 301 and side == 0):
        # Retrospective onset probe. Its timing uses the original verdict only
        # to locate a diagnostic snapshot, never to drive a deployed policy.
        _, snapshot = min(recent, key=lambda item: abs(item[0] - (end - 1.6)))
        branches = {
            mode: probe(env, snapshot, baseline, mode)
            for mode in ("baseline", "center", "press")
        }
        if branches["baseline"] != {"result": outcome, "elapsed": round(end, 3)}:
            raise RuntimeError("identical-state replay failed")
        row["probe"] = {"t": round(snapshot.elapsed, 3), **branches}
    return row


def prospective(seed, side, index, env, baseline):
    """First balanced contact after 2 seconds, selected without outcome information."""
    env.reset(round_seed(seed, 0), index, side)
    env.duel.policies[side] = baseline
    header = {"seed": seed, "side": side, "opponent": ":".join(LEAGUE[index])}
    frame = last_contacts = 0
    while True:
        if frame % 10 == 0:
            sample = describe(env, env.duel.contact_ticks > last_contacts)
            last_contacts = env.duel.contact_ticks
            if (
                sample["t"] >= 2.0
                and sample["contact_last_200ms"]
                and min(sample["margin"], sample["opp_margin"]) > 0.1
                and abs(sample["margin"] - sample["opp_margin"]) < 0.08
            ):
                anchor = env.snapshot()
                branches = {
                    mode: probe(env, anchor, baseline, mode)
                    for mode in ("baseline", "center", "press")
                }
                return {**header, "anchor": sample, "branches": branches}
        verdict, env.elapsed, _ = env.duel.step(env.elapsed)
        if verdict:
            return {**header, "anchor": None, "result": verdict_name(verdict, side)}
        frame += 1


def infer_without_deadline(policy, obs):
    """Same frozen ORT inference; wall-clock contention cannot void analysis."""
    return policy.session.run(
        [policy.output_name], {policy.input_name: obs[None].astype(np.float32)}
    )[0][0]


def matchup(index, seeds, policy, prospective_only=False):
    env = CounterfactualDuel(radius=0.5, time_limit=30)
    baseline = load_policy(PolicySpec(str(policy)))
    for participant in (baseline, *env.opponents):
        participant.act = partial(infer_without_deadline, participant)
    rows = []
    for seed in seeds:
        for side in (0, 1):
            rows.append(
                (prospective if prospective_only else replay)(
                    seed, side, index, env, baseline
                )
            )
        print(":".join(LEAGUE[index]), seed, "done", flush=True)
    return rows


def summarize(rows):
    summary = {}
    for name in ("W", "L", "D"):
        cases = [r for r in rows if r["result"] == name]
        if not cases:
            continue
        summary[name] = {"n": len(cases)}
        for lag in ("2", "1", "0.4"):
            values = [r["landmarks"][lag] for r in cases]
            summary[name][lag] = {
                key: round(float(np.median([s[key] for s in values])), 3)
                for key in values[0]
                if key not in ("t", "contact_last_200ms")
            }
            summary[name][lag]["contact_n"] = sum(
                s["contact_last_200ms"] for s in values
            )
        probes = [r["probe"] for r in cases if "probe" in r]
        summary[name]["probes"] = {
            mode: dict(Counter(p[mode]["result"] for p in probes))
            for mode in ("center", "press")
        }
    visits = defaultdict(Counter)
    for row in rows:
        for kind in row["first_visit"]:
            visits[kind][row["result"]] += 1
    return {"by_outcome": summary, "first_visit_bouts_by_result": dict(visits)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", type=Path, default=Path("meta_policy/results/meta-v2.onnx")
    )
    parser.add_argument("--seeds", default="301,302,303,304,305,306")
    parser.add_argument("--opponents", default="0,1,5,6")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--append-prospective",
        action="store_true",
        help="Append independent first-entry probes to the existing retrospective report.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("meta_policy/results/trace-cases.json")
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    indices = [int(s) for s in args.opponents.split(",")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        chunks = list(
            pool.map(
                partial(
                    matchup,
                    seeds=seeds,
                    policy=args.policy,
                    prospective_only=args.append_prospective,
                ),
                indices,
            )
        )
    rows = [r for chunk in chunks for r in chunk]
    if args.append_prospective:
        report = json.loads(args.output.read_text())
        assert (
            report["policy_sha256"]
            == hashlib.sha256(args.policy.read_bytes()).hexdigest()
        )
        report["prospective"] = {
            "criterion": "first contact in prior 0.2 s after 2 s, both margins >10 cm, absolute margin difference <8 cm",
            "seeds": seeds,
            "opponents": indices,
            "bouts": rows,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["prospective"]))
        raise SystemExit(0)
    report = {
        "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        "radius": 0.5,
        "time_limit": 30,
        "seeds": seeds,
        "opponents": indices,
        "diagnostic_selection": "Four league opponents against which meta-v2 lost on selection.",
        "probe": "Nearest 0.5s snapshot to 1.6s before verdict, intervention for 0.8s then frozen baseline.",
        "summary": summarize(rows),
        "bouts": rows,
    }
    if args.output.is_file():
        prior = json.loads(args.output.read_text())
        if (
            prior.get("policy_sha256") == report["policy_sha256"]
            and "prospective" in prior
        ):
            report["prospective"] = prior["prospective"]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
