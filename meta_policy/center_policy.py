"""Wrap a DuckFight command head with an observable ring-position decision rule."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def build(source, destination, mode="recenter"):
    """Intervene before the existing walker, keeping its scales and command history."""
    model = onnx.load(source)
    if {p.key: p.value for p in model.metadata_props}.get(
        "duckfight_contract"
    ) != "sumo_v1":
        raise ValueError("Expected an autonomous sumo_v1 graph")
    producers = {output: node for node in model.graph.node for output in node.output}
    walker_obs = producers["walker/obs"]
    slots = producers[walker_obs.input[1]]
    if (
        walker_obs.op_type != "Concat"
        or slots.op_type != "Concat"
        or len(slots.input) != 2
    ):
        raise ValueError("Expected a three-command head and ten pose slots")
    command = slots.input[0]
    nodes, initializers = [], []

    def const(value, dtype=np.float32):
        name = f"ring/const{len(initializers)}"
        initializers.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    def op(kind, *inputs, name=None, **attrs):
        output = "ring/" + (name or f"node{len(nodes)}")
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    def col(index):
        return op("Gather", model.graph.input[0].name, const([index], np.int64), axis=1)

    def norm(x, y):
        return op("Sqrt", op("Add", op("Mul", x, x), op("Mul", y, y)))

    def clip(x, low, high):
        return op("Clip", x, const(low), const(high))

    def both(*tests):
        value = tests[0]
        for test in tests[1:]:
            value = op("And", value, test)
        return value

    x, y = col(61), col(62)  # vector to opponent in the local yaw frame
    cx, cy, margin = col(67), col(68), col(69)
    own_radius = norm(cx, cy)
    radius = op("Max", op("Add", own_radius, margin), const(0.01))
    free = op("Div", margin, radius)
    distance = norm(x, y)
    opponent_radius = norm(op("Sub", x, cx), op("Sub", y, cy))
    opponent_free = op("Sub", const(1), op("Div", opponent_radius, radius))
    # When pushing from the inside, preserve the base expert's follow-through.
    advantage = both(
        op("Less", distance, const(0.24)),
        op("Less", opponent_free, const(0.24)),
        op("Greater", free, op("Add", opponent_free, const(0.10))),
        op("Less", col(5), const(-0.55)),
    )
    emergency = op("Less", free, const(0.16))
    # Between 34% and 16% remaining margin, steadily increase the inward bias.
    proximity = clip(op("Div", op("Sub", const(0.34), free), const(0.18)), 0, 1)
    # Walk inward immediately, even when facing outward. Bounded lateral and
    # reverse speeds stay inside the frozen walker's trained command envelope.
    safe_radius = op("Max", own_radius, const(1e-5))
    dx, dy = op("Div", cx, safe_radius), op("Div", cy, safe_radius)
    vx = clip(op("Mul", const(0.43), dx), -0.28, 0.43)
    vy = op("Mul", const(0.27), dy)
    yaw = clip(op("Mul", const(1.3), dy), -1.05, 1.05)
    if mode == "project":
        # A duck can stand near the boundary while already driving inward.
        # Constrain only the unsafe component of the requested translation.
        # In a contested close approach from the outside, first win the inside line.
        forward, lateral, turn = (
            op("Gather", command, const([i], np.int64), axis=1) for i in range(3)
        )
        contested = both(
            op("Less", distance, const(0.23)),
            op("Greater", opponent_free, op("Add", free, const(0.12))),
            op("Less", free, const(0.46)),
        )
        proximity = op("Max", proximity, op("Where", contested, const(0.35), const(0)))
        inward = op("Add", op("Mul", forward, dx), op("Mul", lateral, dy))
        deficit = op("Max", const(0), op("Sub", const(0.20), inward))
        vx = clip(op("Add", forward, op("Mul", dx, deficit)), -0.30, 0.60)
        vy = clip(op("Add", lateral, op("Mul", dy, deficit)), -0.30, 0.30)
        yaw = turn
    elif mode not in ("recenter", "balance", "finish"):
        raise ValueError(f"Unknown center mode {mode}")
    weight = op(
        "Where",
        both(advantage, op("Not", emergency)),
        const(0),
        proximity,
        name="center_weight",
    )
    center = op("Concat", vx, vy, yaw, axis=1)
    mixed = op("Add", command, op("Mul", weight, op("Sub", center, command)))
    controlled = op(
        "Where",
        op("Greater", weight, const(0)),
        mixed,
        command,
        name="edge_command" if mode in ("balance", "finish") else "command",
    )
    if mode == "finish":
        # A prospective, observable opportunity. The diagnostic probes also
        # observe true world velocities; these are unavailable to a submitted ONNX.
        eligible = both(
            advantage,
            op("Not", emergency),
            op("Greater", free, const(0.24)),
            op("Less", col(5), const(-0.88)),
        )
        # Same pursuit command as the finite-horizon replay probe. A target
        # behind the robot always saturates yaw after clipping 2*atan2.
        dist = op("Max", distance, const(1e-6))
        fx = clip(op("Mul", const(0.43), op("Div", x, dist)), -0.22, 0.43)
        fy = op("Mul", const(0.18), op("Div", y, dist))
        front_yaw = clip(
            op("Mul", const(2), op("Atan", op("Div", y, op("Max", x, const(1e-6))))),
            -1,
            1,
        )
        rear_yaw = op("Where", op("Less", y, const(0)), const(-1), const(1))
        turn = op("Where", op("Less", x, const(0)), rear_yaw, front_yaw)
        controlled = op(
            "Where",
            eligible,
            op("Concat", fx, fy, turn, axis=1),
            controlled,
            name="command",
        )
    if mode == "balance":
        # g is gravity in the body frame. d(-g_z)/dt = (omega x g)_z.
        # Detect a tumble during the engagement, while there is room to act.
        up = op("Neg", col(5))
        rate = op("Sub", op("Mul", col(0), col(4)), op("Mul", col(1), col(3)))
        forecast = op("Add", up, op("Mul", const(0.16), clip(rate, -5, 5)))
        unstable = both(
            op("Less", distance, const(0.34)),
            op(
                "Or",
                op("Less", up, const(0.68)),
                both(op("Less", forecast, const(0.78)), op("Less", rate, const(-0.65))),
            ),
            op("Or", op("Not", advantage), op("Less", up, const(0.72))),
        )
        # Reduce stride and yaw during a destabilizing collision. The active
        # walker still controls all joints, including when a fall has begun.
        controlled = op(
            "Where",
            unstable,
            op("Mul", center, const(0.45)),
            controlled,
            name="command",
        )
    slots.input[0] = controlled
    insertion = next(
        i for i, n in enumerate(model.graph.node) if n.output[0] == slots.output[0]
    )
    for i, node in enumerate(nodes):
        model.graph.node.insert(insertion + i, node)
    model.graph.initializer.extend(initializers)
    props = {p.key: p.value for p in model.metadata_props}
    props.update(
        ring_base_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        ring_overlay=mode,
        ring_base=source.name,
    )
    helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    with destination.open("xb") as f:
        f.write(model.SerializeToString())
    return {
        "source": source.name,
        "output": str(destination),
        "diagnostic_weight": weight,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--mode",
        choices=("recenter", "project", "balance", "finish"),
        default="recenter",
    )
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.destination, args.mode)))
