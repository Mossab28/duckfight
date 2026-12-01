"""GRPO for the sumo commander (critic-free, outcome reward).

Group Relative Policy Optimization (Shao et al. 2024, DeepSeekMath) adapted to control:

* a *group* = G episodes from the *same* start: same seed, same opponent, same side.
  The kit simulator and every league opponent are deterministic for a given seed, so the
  only difference inside a group is our own sampled actions. That makes the group mean a
  clean, critic-free baseline: A_i = (R_i - mean(R)) / (std(R) + eps).
* R_i is the episode outcome from ``reward.outcome_reward`` (+1 win, -1 loss, -0.3 draw),
  optionally plus the correct potential-based shaping (``--shaping``).
* every decision of episode i gets advantage A_i (outcome supervision).
* groups where all G episodes have the same outcome carry no signal and are dropped
  (DAPO "dynamic sampling", Yu et al. 2025).
* clipped surrogate with asymmetric clip (DAPO "clip-higher": eps_low 0.2, eps_high 0.28),
  token-level mean over all decisions, and an optional k3 KL penalty to the frozen
  starting policy (``--beta``) so we do not forget what BC/PPO already learnt.

The checkpoint format ({"actor": state_dict}) is the PPO one, so ``ppo/export_ppo.py`` and
``ppo/league_eval.py`` work unchanged.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "ppo"):
    if (candidate / "train_ppo.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import torch  # noqa: E402

from train_ppo import Actor, np_mean, numpy_weights  # noqa: E402

SEALED = set(range(301, 307)) | set(range(601, 611))


def group_worker(conn, worker_id, args):
    from reward import WinEnv

    torch.set_num_threads(1)
    radii = [float(x) for x in os.environ.get("DUCK_RADII", "0.5").split(",")]
    env = WinEnv(radius=radii[worker_id % len(radii)], draw_penalty=args["draw_penalty"],
                 shaping=args["shaping"], gamma=args["gamma"], hold=args["hold"])
    rng = np.random.default_rng(7919 * (worker_id + 1) + args["seed"])
    while True:
        msg = conn.recv()
        if msg is None:
            return
        weights, log_std, tasks, G = msg
        std = np.exp(log_std)
        out = []
        for seed, opp, side in tasks:
            group = []
            for _ in range(G):
                obs = env.reset(seed=seed, opponent=opp, side=side)
                O, A, LP = [], [], []
                ret, done, info = 0.0, False, {}
                while not done:
                    mean = np_mean(weights, obs)
                    act = mean + std * rng.standard_normal(mean.shape)
                    lp = float(-0.5 * (((act - mean) / std) ** 2).sum() - np.log(std).sum()
                               - 0.5 * len(act) * np.log(2 * np.pi))
                    O.append(obs); A.append(act); LP.append(lp)
                    obs, r, done, info = env.step(act)
                    ret += r
                group.append({"obs": np.asarray(O, np.float32), "act": np.asarray(A, np.float32),
                              "logp": np.asarray(LP, np.float32), "ret": ret,
                              "result": info["result"], "reason": info["reason"]})
            out.append({"seed": seed, "opp": opp, "side": side, "episodes": group})
        conn.send(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True, help="PPO/BC checkpoint with an 'actor' key")
    p.add_argument("--out", type=Path, default=HERE / "runs" / "grpo-v1")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--group", type=int, default=8, help="G episodes per start state")
    p.add_argument("--groups-per-worker", type=int, default=1)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--iterations", type=int, default=100000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--beta", type=float, default=0.02, help="KL(pi || pi_init) weight, k3 estimator")
    p.add_argument("--draw-penalty", type=float, default=0.3)
    p.add_argument("--shaping", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--hold", type=int, default=5)
    p.add_argument("--init-std", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from sumo_env import LEAGUE, OBS_DIM

    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() - a.workers)))
    actor, ref = Actor(OBS_DIM), Actor(OBS_DIM)
    state = torch.load(a.init, map_location="cpu")
    actor.load_state_dict(state["actor"]); ref.load_state_dict(state["actor"])
    for q in ref.parameters():
        q.requires_grad_(False)
    with torch.no_grad():
        actor.log_std.fill_(float(np.log(a.init_std)))
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
    log = open(a.out / "log.jsonl", "a")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")

    wargs = {"draw_penalty": a.draw_penalty, "shaping": a.shaping, "gamma": a.gamma, "hold": a.hold, "seed": a.seed}
    ctx = mp.get_context("spawn")
    pipes = []
    for i in range(a.workers):
        parent, child = ctx.Pipe()
        ctx.Process(target=group_worker, args=(child, i, wargs), daemon=True).start()
        pipes.append(parent)

    rng = np.random.default_rng(a.seed)
    stats = np.zeros((len(LEAGUE), 3))  # decayed W L D per opponent
    history, best, t0 = [], -1e9, time.time()
    for it in range(a.iterations):
        if time.time() - t0 > a.minutes * 60:
            break
        games = stats.sum(1) + 1e-6
        score = (stats[:, 0] - stats[:, 1]) / games
        league_w = np.clip(1.0 - score, 0.3, 2.0)
        league_p = league_w / league_w.sum()
        w, ls = numpy_weights(actor)
        for pipe in pipes:
            tasks = []
            for _ in range(a.groups_per_worker):
                s = int(rng.integers(10_000, 2**31))
                while s in SEALED:
                    s = int(rng.integers(10_000, 2**31))
                tasks.append((s, int(rng.choice(len(LEAGUE), p=league_p)), int(rng.integers(2))))
            pipe.send((w, ls, tasks, a.group))
        groups = [g for pipe in pipes for g in pipe.recv()]

        stats *= 0.9
        O, A, LP, ADV = [], [], [], []
        informative, W, L, D = 0, 0, 0, 0
        for g in groups:
            R = np.array([e["ret"] for e in g["episodes"]], dtype=np.float32)
            for e in g["episodes"]:
                stats[g["opp"], {1: 0, -1: 1, 0: 2}[e["result"]]] += 1.0 / a.group
                W += e["result"] == 1; L += e["result"] == -1; D += e["result"] == 0
            if R.std() < 1e-6:
                continue  # every episode ended the same way: no gradient signal
            informative += 1
            adv = (R - R.mean()) / (R.std() + 1e-6)
            for e, ai in zip(g["episodes"], adv):
                O.append(e["obs"]); A.append(e["act"]); LP.append(e["logp"])
                ADV.append(np.full(len(e["obs"]), ai, np.float32))

        rec = {"it": it, "min": round((time.time() - t0) / 60, 1), "groups": len(groups),
               "informative": informative, "W": int(W), "L": int(L), "D": int(D),
               "per_opp_net": [round(float(s), 2) for s in score], "std": actor.log_std.exp().tolist()}
        if informative:
            O = torch.tensor(np.concatenate(O)); A = torch.tensor(np.concatenate(A))
            LP = torch.tensor(np.concatenate(LP)); ADV = torch.tensor(np.concatenate(ADV))
            n = len(O)
            for _ in range(a.epochs):
                perm = torch.randperm(n)
                for i in range(0, n, 2048):
                    idx = perm[i : i + 2048]
                    mean = actor(O[idx])
                    lp = torch.distributions.Normal(mean, actor.log_std.exp()).log_prob(A[idx]).sum(-1)
                    ratio = (lp - LP[idx]).exp()
                    adv = ADV[idx]
                    pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip_low, 1 + a.clip_high) * adv).mean()
                    loss = pg
                    if a.beta > 0:
                        with torch.no_grad():
                            ref_mean = ref(O[idx])
                        ref_lp = torch.distributions.Normal(ref_mean, ref.log_std.exp()).log_prob(A[idx]).sum(-1)
                        d = ref_lp - lp
                        kl = (d.exp() - d - 1).mean()
                        loss = loss + a.beta * kl
                        rec["kl"] = round(float(kl.detach()), 4)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt.step()
            with torch.no_grad():
                actor.log_std.clamp_(np.log(0.1), np.log(0.6))
            rec["decisions"] = n
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()

        history.append((W - L) / max(W + L + D, 1))
        torch.save({"actor": actor.state_dict(), "it": it}, a.out / "last.pt")
        smooth = float(np.mean(history[-5:]))
        if it >= 5 and smooth > best:
            best = smooth
            torch.save({"actor": actor.state_dict(), "it": it, "smooth_net": smooth}, a.out / "best.pt")
        if it % 10 == 0:
            torch.save({"actor": actor.state_dict(), "it": it}, a.out / f"it{it:04d}.pt")
    for pipe in pipes:
        pipe.send(None)


if __name__ == "__main__":
    main()
