"""Smarter scripted sumo commander + frozen walker in one sumo_v1 ONNX graph.

Compared with ``make_fighter.py`` this commander:
- leads the opponent using its relative velocity (obs 63-64),
- aims *past* the opponent, away from the ring centre, so contact pushes it outward,
- charges at a higher speed when close and well aligned,
- still retreats to the centre when its own margin to the edge is small.

Only the participant controller changes; walker weights are frozen and the
observation/action contract is untouched.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

NAMES = (
    "speed",
    "turn_gain",
    "turn_limit",
    "edge_margin",
    "alignment_floor",
    "push_bias",
    "lead_time",
    "charge_speed",
    "charge_distance",
)
LOW = np.array([0.2, 0.5, 0.4, 0.04, 0.0, 0.0, 0.0, 0.3, 0.1])
HIGH = np.array([0.6, 4.0, 2.0, 0.22, 1.0, 0.25, 0.6, 0.6, 0.5])
START = np.array([0.45, 2.0, 0.8, 0.12, 0.0, 0.08, 0.2, 0.55, 0.25])


def parameters(values):
    return {name: float(v) for name, v in zip(NAMES, values, strict=True)}


def compose(
    walker: Path,
    output: Path,
    *,
    speed=0.45,
    turn_gain=2.0,
    turn_limit=0.8,
    edge_margin=0.12,
    alignment_floor=0.0,
    push_bias=0.08,
    lead_time=0.2,
    charge_speed=0.55,
    charge_distance=0.25,
):
    params = dict(
        speed=speed,
        turn_gain=turn_gain,
        turn_limit=turn_limit,
        edge_margin=edge_margin,
        alignment_floor=alignment_floor,
        push_bias=push_bias,
        lead_time=lead_time,
        charge_speed=charge_speed,
        charge_distance=charge_distance,
    )
    for name, lo, hi in zip(NAMES, LOW, HIGH, strict=True):
        v = params[name]
        if not math.isfinite(v) or not lo - 1e-9 <= v <= hi + 1e-9:
            raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new name")

    model = onnx.load(walker, load_external_data=True)
    onnx.external_data_helper.convert_model_from_external_data(model)
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if shape != [1, 61]:
        raise ValueError("The embedded walker must accept [1,61]")
    model = onnx.compose.add_prefix(model, "walker/")
    nodes, constants = [], []
    counter = [0]

    def const(values, dtype=np.float32):
        counter[0] += 1
        key = f"smart/c{counter[0]}"
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), key))
        return key

    def op(kind, *inputs, **attrs):
        counter[0] += 1
        name = f"smart/{kind.lower()}{counter[0]}"
        nodes.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    def field(i):
        return op("Gather", "observation", const([i], np.int64), axis=1)

    def c(v):
        return const([[v]])

    add = lambda a, b: op("Add", a, b)  # noqa: E731
    sub = lambda a, b: op("Sub", a, b)  # noqa: E731
    mul = lambda a, b: op("Mul", a, b)  # noqa: E731
    div = lambda a, b: op("Div", a, b)  # noqa: E731

    def norm(a, b):
        return op("Sqrt", add(add(mul(a, a), mul(b, b)), c(1e-8)))

    x, y, vx, vy, cx, cy, margin = [field(i) for i in (61, 62, 63, 64, 67, 68, 69)]
    zero = c(0.0)

    # Lead the opponent.
    lead = c(lead_time)
    ox, oy = add(x, mul(vx, lead)), add(y, mul(vy, lead))
    # Aim past the opponent, away from the ring centre.
    dx, dy = sub(ox, cx), sub(oy, cy)
    dn = norm(dx, dy)
    bias = c(push_bias)
    px, py = add(ox, mul(div(dx, dn), bias)), add(oy, mul(div(dy, dn), bias))

    near_edge = op("Less", margin, c(edge_margin))
    tx, ty = op("Where", near_edge, cx, px), op("Where", near_edge, cy, py)

    tmax, tmin = const(turn_limit), const(-turn_limit)
    turn = div(mul(ty, c(turn_gain)), add(op("Abs", tx), c(0.1)))
    turn = op("Clip", turn, tmin, tmax)
    behind = op("Less", tx, zero)
    reverse = op("Where", op("GreaterOrEqual", ty, zero), tmax, tmin)
    turn = op("Where", behind, reverse, turn)

    dist = norm(tx, ty)
    alignment = div(tx, dist)
    factor = op("Clip", alignment, const(alignment_floor), const(1.0))
    cruise = mul(c(speed), factor)
    opp_dist = norm(x, y)
    charging = op(
        "And",
        op("Less", opp_dist, c(charge_distance)),
        op("Greater", alignment, c(0.8)),
    )
    charging = op("And", charging, op("Not", near_edge))
    forward = op("Where", charging, c(charge_speed), cruise)
    forward = op("Where", behind, zero, forward)

    proprio = op("Gather", "observation", const(list(range(48)), np.int64), axis=1)
    commands = op("Concat", forward, zero, turn, const(np.zeros((1, 10))), axis=1)
    nodes.append(
        helper.make_node("Concat", [proprio, commands], [model.graph.input[0].name], axis=1)
    )
    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes + original)
    model.graph.initializer.extend(constants)
    del model.graph.input[:]
    model.graph.input.append(
        helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])
    )
    metadata = {p.key: p.value for p in model.metadata_props}
    metadata.update(
        duckfight_contract="sumo_v1",
        commander="smart_scripted",
        walking_policy=walker.name,
        commander_parameters=json.dumps(params, sort_keys=True),
    )
    onnx.helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--walker", type=Path, default=Path("policies/alpha_walking.onnx"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--params", type=Path, help="JSON file with commander parameters")
    for name, default in zip(NAMES, START, strict=True):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=float(default))
    a = p.parse_args()
    values = {n: getattr(a, n) for n in NAMES}
    if a.params:
        values.update(json.loads(a.params.read_text()))
    print(compose(a.walker, a.output, **values))
