"""Collect counterfactual expert rollouts and train a small tactical gate."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from meta_env import EXPERTS, LEAGUE, CounterfactualDuel, expert_dicts, feature_vector
from torch import nn

EXPERT_COUNT = len(EXPERTS)


class Gate(nn.Module):
    def __init__(self, input_dim=17, hidden=32, experts=EXPERT_COUNT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, experts),
        )

    def forward(self, features):
        return self.net(features)


def _collect_chunk(args):
    seeds, radius, time_limit, horizon, stride, explore, base_seed = args
    env = CounterfactualDuel(radius=radius, time_limit=time_limit)
    rng = np.random.default_rng(base_seed)
    rows, scores, episodes = [], [], []
    for seed in seeds:
        opponent = int(rng.integers(len(LEAGUE)))
        side = int(rng.integers(2))
        env.reset(seed=int(seed), opponent=opponent, side=side)
        decision = 0
        while True:
            obs = env.observation()
            if decision % stride == 0:
                anchor = env.snapshot()
                counterfactual = []
                for expert_index in range(len(EXPERTS)):
                    env.restore(anchor)
                    counterfactual.append(env.score_expert(expert_index, horizon))
                env.restore(anchor)
                rows.append(feature_vector(obs))
                scores.append(counterfactual)
                episodes.append(seed)
                best = int(np.argmax(counterfactual))
            else:
                best = 0
            chosen = int(rng.integers(len(EXPERTS))) if rng.random() < explore else best
            verdict, _ = env.step_expert(chosen)
            decision += 1
            if verdict is not None:
                break
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(scores, dtype=np.float32),
        np.asarray(episodes, dtype=np.int64),
    )


def collect(args) -> dict:
    episode_seeds = np.arange(args.seed, args.seed + args.episodes, dtype=np.int64)
    chunks = [
        chunk.tolist()
        for chunk in np.array_split(episode_seeds, args.workers)
        if len(chunk)
    ]
    jobs = [
        (
            chunk,
            args.radius,
            args.time_limit,
            args.horizon,
            args.stride,
            args.explore,
            args.seed + 10_000 + i,
        )
        for i, chunk in enumerate(chunks)
    ]
    if len(jobs) == 1:
        collected = [_collect_chunk(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(jobs)) as executor:
            collected = list(executor.map(_collect_chunk, jobs))
    features = np.concatenate([item[0] for item in collected])
    scores = np.concatenate([item[1] for item in collected])
    episodes = np.concatenate([item[2] for item in collected])
    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.dataset,
        features=features,
        scores=scores,
        episodes=episodes,
        expert_names=np.array([expert.name for expert in EXPERTS]),
    )
    labels = scores.argmax(axis=1)
    return {
        "samples": len(features),
        "episodes": args.episodes,
        "label_counts": {
            expert.name: int((labels == i).sum()) for i, expert in enumerate(EXPERTS)
        },
    }


def _soft_targets(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    # Scores can contain terminal values around +/-10 and small shaping values.
    # Per-row centring makes the soft labels numerically stable.
    return torch.softmax(
        (scores - scores.max(dim=1, keepdim=True).values) / temperature, dim=1
    )


def train(args) -> dict:
    data = np.load(args.dataset)
    x = data["features"].astype(np.float32)
    scores = data["scores"].astype(np.float32)
    episodes = data["episodes"]
    unique = np.unique(episodes)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique)
    split = max(1, round(len(unique) * (1 - args.validation_fraction)))
    train_episodes = set(unique[:split].tolist())
    train_mask = np.array([int(ep) in train_episodes for ep in episodes])
    if train_mask.all():
        train_mask[np.arange(len(train_mask)) % 5 == 0] = False
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.maximum(std, 1e-4)
    xn = (x - mean) / std

    torch.manual_seed(args.seed)
    model = Gate(hidden=args.hidden)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    x_tensor = torch.from_numpy(xn)
    score_tensor = torch.from_numpy(scores)
    target_tensor = _soft_targets(score_tensor, args.target_temperature)
    train_indices = np.flatnonzero(train_mask)

    for _ in range(args.epochs):
        order = rng.permutation(train_indices)
        for start in range(0, len(order), args.batch_size):
            idx = torch.from_numpy(order[start : start + args.batch_size])
            logits = model(x_tensor[idx])
            loss = (
                -(target_tensor[idx] * torch.log_softmax(logits, dim=1))
                .sum(dim=1)
                .mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(x_tensor)
        predicted = logits.argmax(dim=1).numpy()
        oracle = scores.argmax(axis=1)
        chosen_scores = scores[np.arange(len(scores)), predicted]
        oracle_scores = scores.max(axis=1)
    metrics = {}
    for name, mask in (("train", train_mask), ("validation", ~train_mask)):
        metrics[name] = {
            "samples": int(mask.sum()),
            "top1_accuracy": float((predicted[mask] == oracle[mask]).mean()),
            "mean_oracle_regret": float(
                (oracle_scores[mask] - chosen_scores[mask]).mean()
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_mean": mean,
            "feature_std": std,
            "hidden": args.hidden,
            "experts": expert_dicts(),
            "metrics": metrics,
            "target_temperature": args.target_temperature,
            "export_temperature": args.export_temperature,
        },
        args.output,
    )
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", type=Path, default=Path("meta_policy/results/cases.npz")
    )
    p.add_argument("--output", type=Path, default=Path("meta_policy/results/gate.pt"))
    p.add_argument("--episodes", type=int, default=48)
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=10_001)
    p.add_argument("--radius", type=float, default=0.5)
    p.add_argument("--time-limit", type=float, default=15.0)
    p.add_argument(
        "--horizon", type=int, default=6, help="100 ms decisions per rollout"
    )
    p.add_argument(
        "--stride", type=int, default=4, help="label every Nth base decision"
    )
    p.add_argument("--explore", type=float, default=0.35)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=3e-3)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--target-temperature", type=float, default=0.25)
    p.add_argument("--export-temperature", type=float, default=0.35)
    p.add_argument("--skip-collect", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    summary = {}
    if not args.skip_collect:
        summary["collection"] = collect(args)
    summary["training"] = train(args)
    print(json.dumps(summary, indent=2))
