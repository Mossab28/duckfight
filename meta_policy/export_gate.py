"""Export the learned tactical gate and frozen walker as one sumo_v1 ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from meta_env import (
    EXPERT_NAMES,
    EXPERTS,
    PPO_POLICY,
    WALKER,
    blended_command,
    feature_layout,
    feature_vector,
)
from onnx import TensorProto, helper, numpy_helper
from train_gate import Gate, new_artifact


class Graph:
    def __init__(self):
        self.nodes = []
        self.initializers = []
        self.counter = 0

    def const(self, stem, value, dtype=np.float32):
        self.counter += 1
        name = f"meta/{stem}_c{self.counter}"
        self.initializers.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    def node(self, kind, inputs, stem, **attrs):
        self.counter += 1
        name = f"meta/{stem}_{self.counter}"
        self.nodes.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name


def _expert_command(graph: Graph, fields: dict[int, str], expert, prefix: str):
    def c(stem, value):
        return graph.const(f"{prefix}_{stem}", [[value]])

    def scalar(stem, value):
        return graph.const(f"{prefix}_{stem}", value)

    def op(kind, *inputs, stem, **attrs):
        return graph.node(kind, inputs, f"{prefix}_{stem}", **attrs)

    def add(a, b, stem):
        return op("Add", a, b, stem=stem)

    def sub(a, b, stem):
        return op("Sub", a, b, stem=stem)

    def mul(a, b, stem):
        return op("Mul", a, b, stem=stem)

    def div(a, b, stem):
        return op("Div", a, b, stem=stem)

    def norm(a, b, stem):
        aa = mul(a, a, stem=stem + "_aa")
        bb = mul(b, b, stem=stem + "_bb")
        return op(
            "Sqrt",
            add(add(aa, bb, stem + "_sum"), c(stem + "_eps", 1e-8), stem + "_safe"),
            stem=stem,
        )

    x, y, vx, vy = (fields[index] for index in (61, 62, 63, 64))
    cx, cy, margin = (fields[index] for index in (67, 68, 69))
    zero = c("zero", 0.0)
    lead = c("lead", expert.lead_time)
    ox = add(x, mul(vx, lead, "vx_lead"), "ox")
    oy = add(y, mul(vy, lead, "vy_lead"), "oy")
    dx, dy = sub(ox, cx, "dx"), sub(oy, cy, "dy")
    distance_from_centre = norm(dx, dy, "centre_norm")
    px = add(
        ox,
        mul(
            div(dx, distance_from_centre, "dx_norm"),
            c("bias", expert.push_bias),
            "dx_bias",
        ),
        "px",
    )
    py = add(
        oy,
        mul(
            div(dy, distance_from_centre, "dy_norm"),
            c("bias_y", expert.push_bias),
            "dy_bias",
        ),
        "py",
    )
    near_edge = op("Less", margin, c("edge", expert.edge_margin), stem="near_edge")
    tx = op("Where", near_edge, cx, px, stem="tx")
    ty = op("Where", near_edge, cy, py, stem="ty")
    turn_raw = div(
        mul(ty, c("turn_gain", expert.turn_gain), "turn_num"),
        add(op("Abs", tx, stem="abs_tx"), c("turn_eps", 0.1), "turn_den"),
        "turn_raw",
    )
    turn = op(
        "Clip",
        turn_raw,
        scalar("turn_min", -expert.turn_limit),
        scalar("turn_max", expert.turn_limit),
        stem="turn_clip",
    )
    behind = op("Less", tx, zero, stem="behind")
    reverse = op(
        "Where",
        op("GreaterOrEqual", ty, zero, stem="left_side"),
        c("reverse_pos", expert.turn_limit),
        c("reverse_neg", -expert.turn_limit),
        stem="reverse",
    )
    turn = op("Where", behind, reverse, turn, stem="turn")
    target_distance = norm(tx, ty, "target_norm")
    alignment = div(tx, target_distance, "alignment")
    factor = op(
        "Clip",
        alignment,
        scalar("align_min", expert.alignment_floor),
        scalar("align_max", 1.0),
        stem="factor",
    )
    cruise = mul(c("speed", expert.speed), factor, "cruise")
    opponent_distance = norm(x, y, "opponent_norm")
    charging = op(
        "And",
        op(
            "Less",
            opponent_distance,
            c("charge_distance", expert.charge_distance),
            stem="close",
        ),
        op("Greater", alignment, c("charge_alignment", 0.8), stem="aligned"),
        stem="charge_aligned",
    )
    charging = op(
        "And", charging, op("Not", near_edge, stem="safe_edge"), stem="charging"
    )
    forward = op(
        "Where",
        charging,
        c("charge_speed", expert.charge_speed),
        cruise,
        stem="forward_charge",
    )
    forward = op("Where", behind, zero, forward, stem="forward")
    return op("Concat", forward, zero, turn, stem="command", axis=1)


def _ppo_command(graph: Graph):
    """Rebuild the evaluated PPO command head without duplicating its walker."""
    model = onnx.load(PPO_POLICY)
    values = {
        initializer.name: numpy_helper.to_array(initializer)
        for initializer in model.graph.initializer
    }
    x = graph.node(
        "Gather",
        [
            "observation",
            graph.const("ppo_feature_index", values["ppo/feat_idx"], np.int64),
        ],
        "ppo_feature_raw",
        axis=1,
    )
    x = graph.node(
        "Mul",
        [x, graph.const("ppo_feature_scale", values["ppo/feat_scale"])],
        "ppo_feature",
    )
    for index in range(3):
        x = graph.node(
            "Gemm",
            [
                x,
                graph.const(f"ppo_w{index}", values[f"ppo/w{index}"]),
                graph.const(f"ppo_b{index}", values[f"ppo/b{index}"]),
            ],
            f"ppo_fc{index}",
        )
        x = graph.node("Tanh", [x], f"ppo_tanh{index}")
    scaled = graph.node(
        "Mul", [x, graph.const("ppo_half", values["ppo/half"])], "ppo_scaled"
    )
    return graph.node(
        "Add", [scaled, graph.const("ppo_mid", values["ppo/mid"])], "ppo_command"
    )


def export(checkpoint: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    # The checkpoint is produced locally by train_gate and also contains numpy
    # normalisation arrays, so this is intentionally not a weights-only load.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    input_dim = int(saved.get("input_dim", len(saved["feature_mean"])))
    count = saved["state_dict"]["net.2.bias"].numel()
    expert_names = tuple(expert["name"] for expert in saved["experts"])
    if count not in (4, 5) or expert_names != EXPERT_NAMES[:count]:
        raise ValueError(f"Unknown expert layout: {expert_names}")
    gate = Gate(input_dim=input_dim, hidden=int(saved["hidden"]), experts=count)
    gate.load_state_dict(saved["state_dict"])
    gate.eval()
    mean = np.asarray(saved["feature_mean"], dtype=np.float32)
    std = np.asarray(saved["feature_std"], dtype=np.float32)
    temperature = float(saved["export_temperature"])
    alternative_penalty = float(saved.get("alternative_penalty", 0.0))
    feature_index, feature_scale = feature_layout(saved, input_dim)

    walker = onnx.load(WALKER, load_external_data=True)
    onnx.external_data_helper.convert_model_from_external_data(walker)
    shape = [
        dimension.dim_value
        for dimension in walker.graph.input[0].type.tensor_type.shape.dim
    ]
    if shape != [1, 61]:
        raise ValueError(f"Expected a [1,61] walker, got {shape}")
    walker = onnx.compose.add_prefix(walker, "walker/")
    walker_input = walker.graph.input[0].name
    graph = Graph()

    feature_raw = graph.node(
        "Gather",
        ["observation", graph.const("feature_index", feature_index, np.int64)],
        "feature_raw",
        axis=1,
    )
    feature_scaled = graph.node(
        "Mul",
        [feature_raw, graph.const("feature_scale", [feature_scale])],
        "feature_scaled",
    )
    normalized = graph.node(
        "Div",
        [
            graph.node(
                "Sub",
                [feature_scaled, graph.const("feature_mean", [mean])],
                "feature_centred",
            ),
            graph.const("feature_std", [std]),
        ],
        "feature_normalized",
    )
    x = normalized
    layers = [module for module in gate.net if isinstance(module, torch.nn.Linear)]
    for index, layer in enumerate(layers):
        x = graph.node(
            "Gemm",
            [
                x,
                graph.const(f"gate_w{index}", layer.weight.detach().numpy().T),
                graph.const(f"gate_b{index}", layer.bias.detach().numpy()),
            ],
            f"gate_fc{index}",
        )
        if index < len(layers) - 1:
            x = graph.node("Tanh", [x], f"gate_tanh{index}")
    if "alternative_penalty" in saved:
        baseline_logit = graph.node(
            "Gather",
            [x, graph.const("baseline_logit_index", [0], np.int64)],
            "baseline_logit",
            axis=1,
        )
        x = graph.node("Sub", [x, baseline_logit], "gate_relative_logits")
        x = graph.node(
            "Add",
            [
                x,
                graph.const(
                    "alternative_penalty",
                    [[0.0] + [-alternative_penalty] * (count - 1)],
                ),
            ],
            "gate_penalized_logits",
        )
    logits = graph.node(
        "Div",
        [x, graph.const("temperature", [[temperature]])],
        "gate_scaled_logits",
    )
    weights = graph.node("Softmax", [logits], "gate_weights", axis=1)

    fields = {
        index: graph.node(
            "Gather",
            ["observation", graph.const(f"field_{index}", [index], np.int64)],
            f"field_{index}",
            axis=1,
        )
        for index in (61, 62, 63, 64, 67, 68, 69)
    }
    expert_commands = [
        _expert_command(graph, fields, expert, f"expert{index}")
        for index, expert in enumerate(EXPERTS)
    ]
    if count > len(EXPERTS):
        expert_commands.append(_ppo_command(graph))
    commands = []
    for index, command in enumerate(expert_commands):
        weight = graph.node(
            "Gather",
            [weights, graph.const(f"weight_index_{index}", [index], np.int64)],
            f"weight_{index}",
            axis=1,
        )
        commands.append(
            graph.node("Mul", [command, weight], f"weighted_command_{index}")
        )
    mixed = commands[0]
    for index, command in enumerate(commands[1:], start=1):
        mixed = graph.node("Add", [mixed, command], f"command_sum_{index}")
    final_command = mixed
    command_slots = graph.node(
        "Concat",
        [
            final_command,
            graph.const("command_zeros", np.zeros((1, 10), dtype=np.float32)),
        ],
        "command_slots",
        axis=1,
    )
    proprio = graph.node(
        "Gather",
        ["observation", graph.const("proprio_index", list(range(48)), np.int64)],
        "proprio",
        axis=1,
    )
    graph.nodes.append(
        helper.make_node("Concat", [proprio, command_slots], [walker_input], axis=1)
    )

    original_nodes = list(walker.graph.node)
    del walker.graph.node[:]
    walker.graph.node.extend(graph.nodes + original_nodes)
    walker.graph.initializer.extend(graph.initializers)
    del walker.graph.input[:]
    walker.graph.input.append(
        helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72])
    )
    metadata = {item.key: item.value for item in walker.metadata_props}
    metadata.update(
        duckfight_contract="sumo_v1",
        commander="counterfactual_meta_gate",
        walking_policy=WALKER.name,
        gate_experts=json.dumps(expert_names),
        gate_temperature=str(temperature),
        gate_alternative_penalty=str(alternative_penalty),
        gate_validation=json.dumps(saved.get("metrics", {}), sort_keys=True),
    )
    helper.set_model_props(walker, metadata)
    onnx.checker.check_model(walker)
    # Verify both the neural gate and the scripted expert algebra after composition.
    probe = onnx.ModelProto()
    probe.CopyFrom(walker)
    probe.graph.output.append(
        helper.make_tensor_value_info(final_command, TensorProto.FLOAT, [1, 3])
    )
    session = ort.InferenceSession(
        probe.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(42)
    worst = 0.0
    for _ in range(50):
        obs = rng.standard_normal(72).astype(np.float32) * 0.2
        obs[69] = rng.uniform(-0.1, 0.5)
        observed = session.run([final_command], {"observation": obs[None]})[0][0]
        with torch.no_grad():
            features = (feature_vector(obs, feature_index, feature_scale) - mean) / std
            gate_logits = gate(torch.from_numpy(features)[None])
            if "alternative_penalty" in saved:
                gate_logits = gate_logits - gate_logits[:, :1]
                gate_logits[:, 1:] -= alternative_penalty
            gate_logits = gate_logits / temperature
            gate_weights = torch.softmax(gate_logits, dim=1).numpy()[0]
        expected = blended_command(obs, gate_weights)
        worst = max(worst, float(np.max(np.abs(observed - expected))))
    if worst > 2e-5:
        raise RuntimeError(f"ONNX command mismatch: {worst:.3e}")
    with new_artifact(output) as stream:
        onnx.save(walker, stream)
    print(f"{output} (max command diff {worst:.2e})")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
