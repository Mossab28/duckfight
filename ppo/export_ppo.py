"""Export a trained PPO commander + the frozen kit walker as one sumo_v1 ONNX file.

The graph reproduces ``sumo_env.features`` and ``sumo_env.squash`` exactly, uses the
policy mean (no sampling), and feeds [forward, lateral, turn] + 10 zero command slots
to ``alpha_walking`` together with proprioception obs[0:48].
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sumo_env import ACT_HIGH, ACT_LOW, WALKER, features, squash  # noqa: E402
from train_ppo import Actor  # noqa: E402

FEATURE_INDEX = list(range(61, 72)) + [3, 4, 5] + [0, 1, 2]
FEATURE_SCALE = [1.0] * 14 + [0.25] * 3


def export(checkpoint: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    actor = Actor(len(FEATURE_INDEX))
    actor.load_state_dict(torch.load(checkpoint)["actor"])
    layers = [m for m in actor.net if isinstance(m, torch.nn.Linear)]

    model = onnx.load(WALKER, load_external_data=True)
    onnx.external_data_helper.convert_model_from_external_data(model)
    model = onnx.compose.add_prefix(model, "walker/")
    walker_input = model.graph.input[0].name
    nodes, inits = [], []

    def const(name, value, dtype=np.float32):
        inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), "ppo/" + name))
        return "ppo/" + name

    def node(kind, inputs, name, **attrs):
        nodes.append(helper.make_node(kind, inputs, ["ppo/" + name], **attrs))
        return "ppo/" + name

    x = node("Gather", ["observation", const("feat_idx", FEATURE_INDEX, np.int64)], "feat_raw", axis=1)
    x = node("Mul", [x, const("feat_scale", [FEATURE_SCALE])], "feat")
    for i, layer in enumerate(layers):
        w = const(f"w{i}", layer.weight.detach().numpy().T)
        b = const(f"b{i}", layer.bias.detach().numpy())
        x = node("Gemm", [x, w, b], f"fc{i}")
        if i < len(layers) - 1:
            x = node("Tanh", [x], f"tanh{i}")
    x = node("Tanh", [x], "squash")
    half = (ACT_HIGH - ACT_LOW) / 2
    cmd = node("Add", [node("Mul", [x, const("half", [half])], "scaled"), const("mid", [ACT_LOW + half])], "cmd")
    commands = node("Concat", [cmd, const("zeros", np.zeros((1, 10)))], "commands", axis=1)
    proprio = node("Gather", ["observation", const("proprio_idx", list(range(48)), np.int64)], "proprio", axis=1)
    nodes.append(helper.make_node("Concat", [proprio, commands], [walker_input], axis=1))

    original = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes + original)
    model.graph.initializer.extend(inits)
    del model.graph.input[:]
    model.graph.input.append(helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, 72]))
    meta = {p.key: p.value for p in model.metadata_props}
    meta.update(
        duckfight_contract="sumo_v1",
        commander="ppo_mlp",
        walking_policy=WALKER.name,
        commander_training=json.dumps({"checkpoint": checkpoint.name, "algo": "PPO, BC warm start from smart-v3"}),
    )
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    onnx.save(model, output)

    # Self-check: the ONNX commander matches the training-time numpy path.
    import onnxruntime as ort

    sub = onnx.load(output)
    sub.graph.output.append(helper.make_tensor_value_info("ppo/cmd", TensorProto.FLOAT, [1, 3]))
    sess = ort.InferenceSession(sub.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(50):
        obs = rng.standard_normal(72).astype(np.float32) * 0.3
        got = sess.run(["ppo/cmd"], {"observation": obs[None]})[0][0]
        with torch.no_grad():
            want = squash(actor(torch.tensor(features(obs, None))[None]).numpy()[0])
        worst = max(worst, float(np.abs(got - want).max()))
    print(f"{output} (max commander diff vs training path: {worst:.2e})")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.checkpoint, a.output)
