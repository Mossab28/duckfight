"""Screen a long-range intercept and a contact follow-through on the 1 m ring."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from meta_env import KIT, PROJECT_ROOT
from onnx import helper, numpy_helper
from upstream_league import BASELINES, original, play

OUT = Path(__file__).parent / "results/upstream-attack"
BASE = PROJECT_ROOT / "ppo/candidates/ppo-v3-ck1.onnx"
SEEDS = [755, 756, 757]


def build(mode, destination):
    model = onnx.load(BASE)
    graph = model.graph
    head = next(n for n in graph.node if n.output[0] == "ppo/commands")
    base = head.input[0]
    nodes = []

    def c(value, dtype=np.float32):
        name = f"press/c{len(graph.initializer)}"
        graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    def op(kind, *inputs, **kw):
        name = f"press/n{len(nodes)}"
        nodes.append(helper.make_node(kind, inputs, [name], **kw))
        return name

    def col(src, i):
        return op("Gather", src, c([i], np.int64), axis=1)

    def clip(x, lo, hi):
        return op("Clip", x, c(lo), c(hi))

    def norm(x, y):
        return op(
            "Sqrt", op("Max", c(1e-8), op("Add", op("Mul", x, x), op("Mul", y, y)))
        )

    obs = graph.input[0].name
    x, y = col(obs, 61), col(obs, 62)
    vx, vy = col(obs, 63), col(obs, 64)
    cx, cy = col(obs, 67), col(obs, 68)
    dist = norm(x, y)
    # Intercept the opponent's projected position during approach. The learned
    # gait takes short steps and a bounded lateral command can track an oblique line.
    tx = op("Add", x, clip(op("Mul", c(0.18), vx), -0.12, 0.12))
    ty = op("Add", y, clip(op("Mul", c(0.18), vy), -0.12, 0.12))
    length = norm(tx, ty)
    nx, ny = op("Div", tx, length), op("Div", ty, length)
    forward = clip(op("Mul", c(0.55), nx), 0, 0.55)
    lateral = clip(op("Mul", c(0.22), ny), -0.22, 0.22)
    yaw = clip(op("Div", op("Mul", c(1.7), ny), op("Max", nx, c(0.15))), -1.15, 1.15)
    approach = op("Concat", forward, lateral, yaw, axis=1)

    safe = op(
        "And", op("Greater", col(obs, 69), c(0.16)), op("Less", col(obs, 5), c(-0.80))
    )
    sees_target = op("Greater", nx, c(0.38))
    pursue = op("And", safe, op("And", sees_target, op("Greater", dist, c(0.32))))
    command = op("Where", pursue, approach, base)
    if mode == "follow":
        # Inside the opponent, press approximately along its outward radius.
        # Target a point *behind* the opponent so residual yaw/lateral errors
        # do not flip the desired turn when the ducks touch. Keep PPO elsewhere.
        rx, ry = op("Sub", x, cx), op("Sub", y, cy)
        oradius = norm(rx, ry)
        ox, oy = op("Div", rx, oradius), op("Div", ry, oradius)
        dx = op("Add", x, op("Mul", c(0.16), ox))
        dy = op("Add", y, op("Mul", c(0.16), oy))
        length = norm(dx, dy)
        hx, hy = op("Div", dx, length), op("Div", dy, length)
        drive = op(
            "Concat",
            op("Mul", c(0.50), hx),
            op("Mul", c(0.16), hy),
            clip(op("Mul", c(0.88), hy), -0.45, 0.45),
            axis=1,
        )
        inside = op("Greater", oradius, op("Add", norm(cx, cy), c(0.065)))
        aligned = op("And", op("Greater", hx, c(0.75)), op("Greater", x, c(0)))
        continuing = op(
            "And",
            safe,
            op("And", inside, op("And", aligned, op("LessOrEqual", dist, c(0.32)))),
        )
        command = op("Where", continuing, drive, command)
    elif mode != "intercept":
        raise ValueError(mode)
    head.input[0] = command
    i = next(i for i, n in enumerate(graph.node) if n.output[0] == "ppo/commands")
    for j, node in enumerate(nodes):
        graph.node.insert(i + j, node)
    props = {p.key: p.value for p in model.metadata_props}
    props.update(
        approach_mode=mode,
        approach_base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
    )
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    with destination.open("xb") as f:
        f.write(model.SerializeToString())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if any(args.output_dir.glob("*.json")):
        parser.error("Choose a fresh --output-dir to rerun the comparison")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    paths = [BASE]
    for name in ("intercept", "follow"):
        path = args.output_dir / f"attack-{name}.onnx"
        if not path.exists():
            build(name, path)
        paths.append(path)
    matchups = [
        (label, KIT / relative, tactic)
        for label, relative, tactic in (BASELINES[0], BASELINES[2])
        if (KIT / relative).read_bytes() == original(relative)
    ]
    if len(matchups) != 2:
        raise ValueError("Upstream opponent changed")
    jobs = [(p, 1.0, opp, SEEDS) for p in paths for opp in matchups]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(play, jobs):
            report = result["report"]
            print(
                result["candidate"],
                result["opponent"],
                report["wins"],
                report["draws"],
                flush=True,
            )
            path = args.output_dir / f"{result['candidate']}-{result['opponent']}.json"
            with path.open("x") as f:
                json.dump(result, f, indent=2)
                f.write("\n")


if __name__ == "__main__":
    main()
