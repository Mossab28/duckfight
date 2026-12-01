"""Screen local adjustments of PPO commands against the two upstream exhibition tactics."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from compare_center import matchup
from meta_env import PROJECT_ROOT, Rules
from onnx import helper, numpy_helper

SEEDS = [751, 752, 753, 754]
MATCHUPS = (("alpha_walking.onnx", "pressure"), ("velstand.onnx", "counter"))
BASE = PROJECT_ROOT / "ppo/candidates/ppo-v3-ck1.onnx"
VARIANTS = ("sidestep", "brace", "drive")
OUT = Path(__file__).parent / "results/upstream-tuning"


def build(mode, out):
    """Vary the approach to a frontal encounter while there is room in the ring."""
    model = onnx.load(BASE)
    graph = model.graph
    before_walker = next(n for n in graph.node if n.output[0] == "ppo/commands")
    command = before_walker.input[0]
    nodes = []

    def const(x, dtype=np.float32):
        name = f"approach/c{len(graph.initializer)}"
        graph.initializer.append(
            numpy_helper.from_array(np.asarray(x, dtype=dtype), name)
        )
        return name

    def op(kind, *inputs, **kw):
        name = f"approach/{len(nodes)}"
        nodes.append(helper.make_node(kind, inputs, [name], **kw))
        return name

    def col(src, i):
        return op("Gather", src, const([i], np.int64), axis=1)

    def clip(x, low, high):
        return op("Clip", x, const(low), const(high))

    obs = graph.input[0].name
    x, y = col(obs, 61), col(obs, 62)
    dist = op("Sqrt", op("Add", op("Mul", x, x), op("Mul", y, y)))
    forward, lateral, turn = (col(command, i) for i in range(3))
    # All gates run on legal observations and default to PPO near our own edge.
    safe = op(
        "And",
        op("Greater", col(obs, 69), const(0.13)),
        op("Less", col(obs, 5), const(-0.75)),
    )
    front = op("And", op("Greater", x, const(0)), op("Less", op("Abs", y), const(0.14)))
    eligible = op("And", safe, front)
    if mode == "sidestep":
        # Offset the initial contact from the opponent's centreline. Turn back
        # towards them as the PPO continues to track when close.
        eligible = op(
            "And",
            eligible,
            op("And", op("Greater", dist, const(0.20)), op("Less", dist, const(0.58))),
        )
        left = op(
            "Where",
            op("GreaterOrEqual", col(obs, 68), const(0)),
            const(1.0),
            const(-1.0),
        )
        lateral = clip(op("Add", lateral, op("Mul", left, const(0.095))), -0.3, 0.3)
    elif mode == "brace":
        # Shorter strides and less yaw during the head-on collision.
        eligible = op("And", eligible, op("Less", dist, const(0.25)))
        forward = op("Mul", forward, const(0.73))
        lateral = op("Mul", lateral, const(0.65))
        turn = op("Mul", turn, const(0.62))
    elif mode == "drive":
        # Keep driving straight through a centred contact instead of turning
        # past it. Let PPO resume immediately if the target slips to a flank.
        eligible = op("And", eligible, op("Less", dist, const(0.27)))
        forward = clip(op("Add", forward, const(0.09)), -0.30, 0.60)
        lateral = op("Mul", lateral, const(0.80))
        turn = op("Mul", turn, const(0.60))
    else:
        raise ValueError(mode)
    adjusted = op("Concat", forward, lateral, turn, axis=1)
    before_walker.input[0] = op("Where", eligible, adjusted, command)
    insert_at = next(
        i for i, n in enumerate(graph.node) if n.output[0] == "ppo/commands"
    )
    for offset, node in enumerate(nodes):
        graph.node.insert(insert_at + offset, node)
    props = {p.key: p.value for p in model.metadata_props}
    props.update(
        approach_mode=mode,
        approach_base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
    )
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    with out.open("xb") as f:
        f.write(model.SerializeToString())


def play(job):
    mode, candidate, entry = job
    rules = Rules(radius=0.5, time_limit=30.0, max_rounds=1, wins_to_take_match=1)
    bouts, signature, hashes = matchup(candidate, rules, SEEDS, entry)
    return {
        "mode": mode,
        "opponent": entry,
        "candidate_sha256": hashes[0],
        "opponent_sha256": hashes[1],
        "signature": signature,
        "rules": rules.to_dict(),
        "bouts": bouts,
        "WLD": [sum(b["outcome"] == s for b in bouts) for s in "WLD"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for mode in ("ppo", *VARIANTS):
        candidate = BASE if mode == "ppo" else args.output / f"ppo-{mode}.onnx"
        if mode != "ppo":
            build(mode, candidate)
        jobs.extend((mode, candidate, entry) for entry in MATCHUPS)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(play, jobs):
            name, tactic = result["mode"], result["opponent"][1]
            with (args.output / f"{name}-{tactic}.json").open("x") as f:
                json.dump(result, f, indent=2)
            print(name, tactic, result["WLD"], flush=True)


if __name__ == "__main__":
    main()
