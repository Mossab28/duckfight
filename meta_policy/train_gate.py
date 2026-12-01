"""Collect counterfactual expert rollouts and train a small tactical gate."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from meta_env import (
    EXPERT_NAMES,
    FEATURE_INDEX,
    FEATURE_SCALE,
    LEAGUE,
    CounterfactualDuel,
    expert_dicts,
    feature_layout,
    feature_vector,
)
from torch import nn

EXPERT_COUNT = len(EXPERT_NAMES)
FEATURE_DIM = len(FEATURE_INDEX)


@contextmanager
def new_artifact(path: Path):
    """Publish a complete file exclusively, even with concurrent experiment runs."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        yield temp.file
        temp.flush()
        os.link(temp.name, path)


class Gate(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM, hidden=64, experts=EXPERT_COUNT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, experts),
        )

    def forward(self, features):
        return self.net(features)


def _run_conservative_rollout(
    env,
    candidate,
    candidate_decisions,
    continuation_decisions,
    action_hold,
    start_potential,
):
    """Try one candidate briefly, then always fall back to smart-v3."""
    budget = candidate_decisions + continuation_decisions
    used = 0
    verdict = None
    for _ in range(candidate_decisions):
        verdict, _ = env.step_expert(candidate, hold=action_hold)
        used += 1
        if verdict is not None:
            break
    if verdict is None:
        for _ in range(continuation_decisions):
            verdict, _ = env.step_expert(0, hold=action_hold)
            used += 1
            if verdict is not None:
                break
    if verdict is not None:
        return env.terminal_score(verdict, used, budget)
    return env.state_score(start_potential)


def _collect_chunk(args):
    (
        seeds,
        radius,
        time_limit,
        candidate_decisions,
        continuation_decisions,
        action_hold,
        stride,
        explore,
        advantage_threshold,
        rollout_replicates,
        base_seed,
    ) = args
    env = CounterfactualDuel(radius=radius, time_limit=time_limit)
    rng = np.random.default_rng(base_seed)
    rows, scores, raw_scores, episodes = [], [], [], []
    for seed in seeds:
        # Consecutive episode seeds cover every opponent and both physical sides
        # before repeating, instead of trusting a small random sample.
        opponent = int(seed % len(LEAGUE))
        side = int((seed // len(LEAGUE)) % 2)
        env.reset(seed=int(seed), opponent=opponent, side=side)
        decision = 0
        while True:
            obs = env.observation()
            if decision % stride == 0:
                anchor = env.snapshot()
                start_potential = env.potential()
                counterfactual = np.zeros(EXPERT_COUNT, dtype=np.float64)
                for replicate in range(rollout_replicates):
                    env.restore(anchor)
                    future_seed = (
                        int(seed) * 1_000_003 + decision * 97 + replicate * 7_919
                    ) % (2**32)
                    env.reseed_future_delays(future_seed)
                    replicate_anchor = env.snapshot()
                    for expert_index in range(EXPERT_COUNT):
                        env.restore(replicate_anchor)
                        counterfactual[expert_index] += _run_conservative_rollout(
                            env,
                            candidate=expert_index,
                            candidate_decisions=candidate_decisions,
                            continuation_decisions=continuation_decisions,
                            action_hold=action_hold,
                            start_potential=start_potential,
                        )
                counterfactual /= rollout_replicates
                env.restore(anchor)
                # Expert zero is the trusted smart-v3 fallback. Alternatives
                # must beat its identical continuation by a robust margin.
                advantage = counterfactual - counterfactual[0]
                decision_score = advantage.copy()
                decision_score[1:] -= advantage_threshold
                decision_score[0] = 0.0
                rows.append(feature_vector(obs))
                scores.append(decision_score)
                raw_scores.append(counterfactual)
                episodes.append(seed)
                best = int(np.argmax(decision_score))
            else:
                best = 0
            chosen = int(rng.integers(EXPERT_COUNT)) if rng.random() < explore else best
            verdict, _ = env.step_expert(chosen, hold=action_hold)
            decision += 1
            if verdict is not None:
                break
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(scores, dtype=np.float32),
        np.asarray(raw_scores, dtype=np.float32),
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
            args.candidate_decisions,
            args.continuation_decisions,
            args.action_hold,
            args.stride,
            args.explore,
            args.advantage_threshold,
            args.rollout_replicates,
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
    raw_scores = np.concatenate([item[2] for item in collected])
    episodes = np.concatenate([item[3] for item in collected])
    with new_artifact(args.dataset) as stream:
        np.savez_compressed(
            stream,
            features=features,
            scores=scores,
            raw_scores=raw_scores,
            episodes=episodes,
            expert_names=np.array(EXPERT_NAMES),
            feature_index=np.asarray(FEATURE_INDEX, dtype=np.int64),
            feature_scale=FEATURE_SCALE,
            collection_config=json.dumps(
                {
                    "seed": args.seed,
                    "episodes": args.episodes,
                    "workers": args.workers,
                    "radius": args.radius,
                    "time_limit": args.time_limit,
                    "explore": args.explore,
                    "candidate_decisions": args.candidate_decisions,
                    "continuation_decisions": args.continuation_decisions,
                    "action_hold": args.action_hold,
                    "stride": args.stride,
                    "advantage_threshold": args.advantage_threshold,
                    "rollout_replicates": args.rollout_replicates,
                },
                sort_keys=True,
            ),
        )
    labels = scores.argmax(axis=1)
    return {
        "samples": len(features),
        "episodes": args.episodes,
        "fallback_fraction": float((labels == 0).mean()),
        "mean_best_advantage": float(
            (raw_scores[:, 1:].max(axis=1) - raw_scores[:, 0]).mean()
        ),
        "label_counts": {
            expert_name: int((labels == i).sum())
            for i, expert_name in enumerate(EXPERT_NAMES)
        },
    }


def _soft_targets(scores: torch.Tensor, temperature: float) -> torch.Tensor:
    # Scores can contain terminal values around +/-10 and small shaping values.
    # Per-row centring makes the soft labels numerically stable.
    return torch.softmax(
        (scores - scores.max(dim=1, keepdim=True).values) / temperature, dim=1
    )


def episode_train_mask(episodes, validation_fraction, rng):
    unique = np.unique(episodes)
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie between 0 and 1.")
    if unique.size < 2:
        raise ValueError(
            "Training with episode-level validation requires at least two episodes."
        )
    # Keep every opponent/side pair represented on both sides when enough
    # episodes exist. With consecutive seeds the pair id is seed modulo 14.
    train_episodes = set()
    for pair in np.unique(unique % (2 * len(LEAGUE))):
        group = unique[unique % (2 * len(LEAGUE)) == pair].copy()
        rng.shuffle(group)
        validation_count = (
            min(len(group) - 1, max(1, round(len(group) * validation_fraction)))
            if len(group) > 1
            else 0
        )
        train_episodes.update(group[validation_count:].tolist())
    if len(train_episodes) == len(unique):
        rng.shuffle(unique)
        heldout_count = min(
            len(unique) - 1, max(1, round(len(unique) * validation_fraction))
        )
        train_episodes.difference_update(unique[:heldout_count].tolist())
    return np.isin(episodes, list(train_episodes))


def train(args) -> dict:
    with np.load(args.dataset) as data:
        x = data["features"].astype(np.float32)
        scores = data["scores"].astype(np.float32)
        episodes = data["episodes"]
        feature_index, feature_scale = feature_layout(data, x.shape[1])
        names = tuple(data["expert_names"].tolist())
    if (
        len(names) not in (4, 5)
        or names != EXPERT_NAMES[: len(names)]
        or scores.shape != (len(x), len(names))
    ):
        raise ValueError(f"Unknown expert layout: {names}")
    rng = np.random.default_rng(args.seed)
    train_mask = episode_train_mask(episodes, args.validation_fraction, rng)
    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.maximum(std, 1e-4)
    xn = (x - mean) / std

    torch.manual_seed(args.seed)
    model = Gate(input_dim=x.shape[1], hidden=args.hidden, experts=len(names))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    x_tensor = torch.from_numpy(xn)
    score_tensor = torch.from_numpy(scores)
    target_tensor = _soft_targets(score_tensor, args.target_temperature)
    value_target = torch.clamp(score_tensor - score_tensor[:, :1], -1.0, 1.0)
    train_indices = np.flatnonzero(train_mask)

    for _ in range(args.epochs):
        order = rng.permutation(train_indices)
        for start in range(0, len(order), args.batch_size):
            idx = torch.from_numpy(order[start : start + args.batch_size])
            logits = model(x_tensor[idx])
            if args.loss == "regression":
                relative = logits - logits[:, :1]
                loss = torch.nn.functional.smooth_l1_loss(
                    relative, value_target[idx], beta=0.05
                )
            else:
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
    with new_artifact(args.output) as stream:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_mean": mean,
                "feature_std": std,
                "hidden": args.hidden,
                "input_dim": x.shape[1],
                "feature_index": list(feature_index),
                "feature_scale": feature_scale,
                "experts": expert_dicts()[: len(names)],
                "validation_seeds": np.unique(episodes[~train_mask]).tolist(),
                "training_config": {
                    "seed": args.seed,
                    "learning_rate": args.learning_rate,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "validation_fraction": args.validation_fraction,
                },
                "metrics": metrics,
                "target_temperature": args.target_temperature,
                "export_temperature": args.export_temperature,
                "alternative_penalty": args.alternative_penalty,
                "loss": args.loss,
            },
            stream,
        )
    return metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", type=Path, default=Path("meta_policy/results/cases-v3.npz")
    )
    p.add_argument(
        "--output", type=Path, default=Path("meta_policy/results/gate-v3.pt")
    )
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=10_001)
    p.add_argument("--radius", type=float, default=0.5)
    p.add_argument("--time-limit", type=float, default=15.0)
    p.add_argument("--candidate-decisions", type=int, default=1)
    p.add_argument("--continuation-decisions", type=int, default=125)
    p.add_argument(
        "--action-hold",
        type=int,
        default=1,
        help="official 20 ms frames per decision; one matches ONNX runtime",
    )
    p.add_argument(
        "--stride", type=int, default=25, help="label every Nth 20 ms decision"
    )
    p.add_argument("--explore", type=float, default=0.20)
    p.add_argument("--advantage-threshold", type=float, default=0.005)
    p.add_argument("--rollout-replicates", type=int, default=2)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=3e-3)
    p.add_argument("--validation-fraction", type=float, default=0.2)
    p.add_argument("--target-temperature", type=float, default=0.005)
    p.add_argument("--export-temperature", type=float, default=0.05)
    p.add_argument("--alternative-penalty", type=float, default=0.05)
    p.add_argument("--loss", choices=("regression", "soft"), default="regression")
    p.add_argument("--skip-collect", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.output.exists() or (not args.skip_collect and args.dataset.exists()):
        raise SystemExit(
            "Output already exists. Choose a new path or use --skip-collect with a new checkpoint path."
        )
    if not args.skip_collect and args.episodes < 2:
        raise SystemExit("Supply at least two episodes for training with validation.")
    summary = {}
    if not args.skip_collect:
        summary["collection"] = collect(args)
    summary["training"] = train(args)
    print(json.dumps(summary, indent=2))
