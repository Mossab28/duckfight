"""Embed a small scripted sumo commander AND a frozen walker in one ONNX graph.

This is an export/composition example, not a trained high-level sumo policy.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def compose(
    walker: Path,
    output: Path,
    speed: float = 0.45,
    *,
    edge_margin: float = 0.12,
    turn_gain: float = 3.0,
    turn_limit: float = 2.0,
    alignment_floor: float = 1.0,
):
    if not 0 < speed <= 0.6:
        raise ValueError("Use a finite speed in (0, 0.6]")
    for name, value, lower, upper in [
        ("edge_margin", edge_margin, 0, 0.4),
        ("turn_gain", turn_gain, 0.1, 8),
        ("turn_limit", turn_limit, 0.1, 2),
        ("alignment_floor", alignment_floor, 0, 1),
    ]:
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{name} must be finite and between {lower} and {upper}")
    if output.exists():
        raise FileExistsError("Choose a new output file; existing policies are not overwritten")
    model = onnx.load(walker, load_external_data=True)
    onnx.external_data_helper.convert_model_from_external_data(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError("Expected a feed-forward walking policy")
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if shape != [1, 61]:
        raise ValueError("The embedded walker must accept [1,61]")
    model = onnx.compose.add_prefix(model, "walker/")
    nodes, constants = [], []

    def const(name, values, dtype=np.float32):
        key = "sumo/" + name
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), key))
        return key

    def node(op, inputs, name, **attrs):
        name = "sumo/" + name
        nodes.append(helper.make_node(op, inputs, [name], **attrs))
        return name

    def field(index):
        return node(
            "Gather",
            ["observation", const(f"index{index}", [index], np.int64)],
            f"field{index}",
            axis=1,
        )

    zero, turn_max = const("zero", [[0]]), const("turn_max", turn_limit)
    turn_min, boundary = const("turn_min", -turn_limit), const("boundary", [[edge_margin]])
    x, y, cx, cy, margin = [field(i) for i in [61, 62, 67, 68, 69]]
    near_edge = node("Less", [margin, boundary], "near_edge")
    target_x = node("Where", [near_edge, cx, x], "target_x")
    target_y = node("Where", [near_edge, cy, y], "target_y")
    denominator = node(
        "Add", [node("Abs", [target_x], "abs_x"), const("epsilon", [[0.1]])], "denominator"
    )
    turn = node(
        "Div",
        [node("Mul", [target_y, const("gain", [[turn_gain]])], "turn_gain"), denominator],
        "turn",
    )
    turn = node("Clip", [turn, turn_min, turn_max], "bounded_turn")
    behind = node("Less", [target_x, zero], "behind")
    reverse_turn = node(
        "Where",
        [node("GreaterOrEqual", [target_y, zero], "left"), turn_max, turn_min],
        "reverse_turn",
    )
    turn = node("Where", [behind, reverse_turn, turn], "yaw_rate")
    squared = node(
        "Add",
        [
            node("Mul", [target_x, target_x], "x_squared"),
            node("Mul", [target_y, target_y], "y_squared"),
        ],
        "distance_squared",
    )
    length = node(
        "Sqrt",
        [node("Add", [squared, const("norm_epsilon", [[1e-8]])], "safe_distance")],
        "distance",
    )
    alignment = node("Div", [target_x, length], "alignment")
    factor = node(
        "Clip",
        [alignment, const("alignment_floor", alignment_floor), const("one", 1.0)],
        "speed_factor",
    )
    forward_speed = node("Mul", [const("speed", [[speed]]), factor], "forward_speed")
    forward = node("Where", [behind, zero, forward_speed], "forward")
    proprio = node(
        "Gather",
        ["observation", const("proprio_indices", list(range(48)), np.int64)],
        "proprio",
        axis=1,
    )
    commands = node(
        "Concat",
        [forward, zero, turn, const("pose_commands", np.zeros((1, 10)))],
        "commands",
        axis=1,
    )
    nodes.append(
        helper.make_node("Concat", [proprio, commands], [model.graph.input[0].name], axis=1)
    )
    original_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes + original_nodes)
    model.graph.initializer.extend(constants)
    del model.graph.input[:]
    model.graph.input.append(
        helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])
    )
    metadata = {item.key: item.value for item in model.metadata_props}
    metadata.update(
        duckfight_contract="sumo_v1", commander="scripted_example", walking_policy=walker.name
    )
    metadata["commander_parameters"] = json.dumps(
        {
            "speed": speed,
            "edge_margin": edge_margin,
            "turn_gain": turn_gain,
            "turn_limit": turn_limit,
            "alignment_floor": alignment_floor,
        },
        sort_keys=True,
    )
    helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, output, save_as_external_data=False)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walker", type=Path, default=Path("policies/alpha_walking.onnx"))
    parser.add_argument("--output", type=Path, default=Path("policies/my-fighter.onnx"))
    parser.add_argument("--speed", type=float, default=0.45)
    parser.add_argument("--edge-margin", type=float, default=0.12)
    parser.add_argument("--turn-gain", type=float, default=3.0)
    parser.add_argument("--turn-limit", type=float, default=2.0)
    parser.add_argument("--alignment-floor", type=float, default=1.0)
    args = parser.parse_args()
    print(
        compose(
            args.walker,
            args.output,
            args.speed,
            edge_margin=args.edge_margin,
            turn_gain=args.turn_gain,
            turn_limit=args.turn_limit,
            alignment_floor=args.alignment_floor,
        )
    )
