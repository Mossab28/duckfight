"""Convert common PufferLib actor state-dicts to ppo/export_ppo.py's format."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch


def convert(source: Path, output: Path) -> Path:
    state = torch.load(source, map_location="cpu")
    state = state.get("state_dict", state)
    # Puffer agents often prefix the policy with actor./policy.; retain Linear
    # tensors in their ordered sequence, which is robust to those prefixes.
    tensors = [(k, v) for k, v in state.items() if k.endswith(("weight", "bias")) and v.ndim in (1, 2)]
    tensors.sort(key=lambda kv: [int(x) for x in re.findall(r"\d+", kv[0])] or [999])
    if len(tensors) < 6:
        raise ValueError("expected three actor Linear layers in checkpoint")
    actor = {}
    for i, (_, tensor) in enumerate(tensors[:6]):
        actor[f"net.{i // 2 * 2}.{('weight', 'bias')[i % 2]}"] = tensor
    log_std = next((v for k, v in state.items() if k.endswith("log_std")), torch.full((3,), -1.0))
    actor["log_std"] = log_std
    torch.save({"actor": actor}, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(convert(args.source, args.output))
