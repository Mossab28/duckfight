"""PPO for the sumo commander, warm-started by behaviour cloning of smart-v3.

Stage 1 (--bc-episodes): play smart-v3's own commander through SumoEnv against the
league and clone its [forward, lateral, turn] commands into the policy mean.
Stage 2: PPO with parallel CPU workers against the opponent league.

Workers run a numpy copy of the policy; the learner is torch on CPU.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim=3, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, obs_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def numpy_weights(actor):
    return [p.detach().numpy().copy() for p in actor.net.parameters()], actor.log_std.detach().numpy().copy()


def np_mean(weights, x):
    (w1, b1, w2, b2, w3, b3) = weights
    h = np.tanh(x @ w1.T + b1)
    h = np.tanh(h @ w2.T + b2)
    return h @ w3.T + b3


# ---------------------------------------------------------------- workers

def _smart_commander():
    import onnx
    import onnxruntime as ort
    from sumo_env import POLICIES

    m = onnx.load(str(POLICIES / "smart-v3.onnx"))
    m.graph.output.append(onnx.helper.make_tensor_value_info("smart/concat84", onnx.TensorProto.FLOAT, [1, 13]))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return lambda obs: sess.run(["smart/concat84"], {"observation": obs[None].astype(np.float32)})[0][0, :3]


def bc_worker(args):
    seed, episodes, weights = args
    from sumo_env import SumoEnv, features, ACT_LOW, ACT_HIGH, HOLD

    env = SumoEnv(weights=weights)
    teacher = _smart_commander()
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(episodes):
        env.reset(seed=int(rng.integers(10_000, 2**31)))
        done = False
        while not done:
            obs = env._obs()
            cmd = teacher(obs)
            X.append(features(obs, None))
            Y.append(cmd)
            # drive the teacher at the commander rate used by the learner
            z = 2 * (cmd - ACT_LOW) / (ACT_HIGH - ACT_LOW) - 1
            _, _, done, _ = env.step(np.arctanh(np.clip(z, -0.999, 0.999)))
    return np.array(X), np.array(Y)


def rollout_worker(conn, worker_id, league_weights, shaping, hold=5, timeout_penalty=0.1, seed=0):
    from sumo_env import SumoEnv

    torch.set_num_threads(1)
    radii = [float(x) for x in os.environ.get("DUCK_RADII", "0.5").split(",")]
    env = SumoEnv(radius=radii[worker_id % len(radii)], weights=league_weights, shaping=shaping, hold=hold,
                  timeout_penalty=timeout_penalty)
    env.rng = np.random.default_rng(1000 + worker_id + 100 * seed)
    rng = np.random.default_rng(2000 + worker_id + 100 * seed)
    obs = env.reset()
    while True:
        msg = conn.recv()
        if msg is None:
            return
        weights, log_std, n_steps, new_league = msg
        if new_league is not None:
            env.weights = np.asarray(new_league)
        std = np.exp(log_std)
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done")}
        results = []
        for _ in range(n_steps):
            mean = np_mean(weights, obs)
            act = mean + std * rng.standard_normal(mean.shape)
            logp = float(-0.5 * (((act - mean) / std) ** 2).sum() - np.log(std).sum() - 0.5 * len(act) * np.log(2 * np.pi))
            nxt, r, done, info = env.step(act)
            buf["obs"].append(obs); buf["act"].append(act); buf["logp"].append(logp)
            buf["rew"].append(r); buf["done"].append(done)
            if done:
                results.append((info["opponent"], info["result"], info["reason"]))
                obs = env.reset()
            else:
                obs = nxt
        out = {k: np.asarray(v, dtype=np.float32) for k, v in buf.items()}
        out["last_obs"] = np.asarray(obs, dtype=np.float32)
        out["results"] = results
        conn.send(out)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "runs" / "ppo-v1")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--bc-episodes", type=int, default=8, help="per worker")
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--steps", type=int, default=512, help="decisions per worker per iteration")
    p.add_argument("--minutes", type=float, default=120)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--shaping", type=float, default=2.0)
    p.add_argument("--init", type=Path, help="start from a saved checkpoint")
    p.add_argument("--hold", type=int, default=5, help="control steps (20 ms) per decision")
    p.add_argument("--timeout-penalty", type=float, default=0.1)
    p.add_argument("--init-std", type=float, default=None, help="reset exploration std after init")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--boost", default="", help="extra sampling weight per league index, e.g. '6:2,7:2'")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from sumo_env import OBS_DIM, LEAGUE, ACT_LOW, ACT_HIGH

    torch.manual_seed(a.seed)
    log_args = {k: str(v) for k, v in vars(a).items()}
    torch.set_num_threads(2)
    actor, critic = Actor(OBS_DIM), Critic(OBS_DIM)
    log = open(a.out / "log.jsonl", "a")
    log.write(json.dumps({"args": log_args}) + "\n")
    t0 = time.time()

    if a.init:
        state = torch.load(a.init)
        actor.load_state_dict(state["actor"]); critic.load_state_dict(state["critic"])
    elif a.bc_episodes > 0:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers) as pool:
            parts = pool.map(bc_worker, [(i, a.bc_episodes, None) for i in range(a.workers)])
        X = torch.tensor(np.concatenate([x for x, _ in parts]))
        Y = np.concatenate([y for _, y in parts])
        z = np.clip(2 * (Y - ACT_LOW) / (ACT_HIGH - ACT_LOW) - 1, -0.995, 0.995)
        T = torch.tensor(np.arctanh(z), dtype=torch.float32)
        opt = torch.optim.Adam(actor.net.parameters(), lr=1e-3)
        for epoch in range(300):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 512):
                idx = perm[i : i + 512]
                loss = ((actor(X[idx]) - T[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        print(f"BC: {len(X)} samples, loss {loss.item():.4f}, {time.time() - t0:.0f}s", flush=True)
        log.write(json.dumps({"bc_samples": len(X), "bc_loss": loss.item()}) + "\n")
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, a.out / "bc.pt")

    if a.init_std is not None:
        with torch.no_grad():
            actor.log_std.fill_(float(np.log(a.init_std)))
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for i in range(a.workers):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=rollout_worker, args=(child, i, None, a.shaping, a.hold, a.timeout_penalty, a.seed), daemon=True)
        proc.start(); pipes.append(parent); procs.append(proc)

    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=a.lr)
    league_w = np.ones(len(LEAGUE))
    stats = np.zeros((len(LEAGUE), 3))  # W L D (decayed)
    best = -1e9
    for it in range(a.iterations):
        if time.time() - t0 > a.minutes * 60:
            break
        w, ls = numpy_weights(actor)
        for pipe in pipes:
            pipe.send((w, ls, a.steps, league_w.tolist()))
        batches = [pipe.recv() for pipe in pipes]

        obs_l, act_l, logp_l, adv_l, ret_l = [], [], [], [], []
        stats *= 0.9
        for b in batches:
            for opp, res, _ in b["results"]:
                stats[opp, {1: 0, -1: 1, 0: 2}[res]] += 1
            with torch.no_grad():
                v = critic(torch.tensor(b["obs"])).numpy()
                v_last = critic(torch.tensor(b["last_obs"])[None]).numpy()[0]
            rew, done = b["rew"], b["done"]
            adv = np.zeros_like(rew)
            gae = 0.0
            for t in reversed(range(len(rew))):
                nv = v_last if t == len(rew) - 1 else v[t + 1]
                nonterm = 1.0 - done[t]
                delta = rew[t] + a.gamma * nv * nonterm - v[t]
                gae = delta + a.gamma * a.lam * nonterm * gae
                adv[t] = gae
            obs_l.append(b["obs"]); act_l.append(b["act"]); logp_l.append(b["logp"])
            adv_l.append(adv); ret_l.append(adv + v)
        O = torch.tensor(np.concatenate(obs_l)); A = torch.tensor(np.concatenate(act_l))
        LP = torch.tensor(np.concatenate(logp_l)); ADV = torch.tensor(np.concatenate(adv_l))
        RET = torch.tensor(np.concatenate(ret_l))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(O)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 1024):
                idx = perm[i : i + 1024]
                mean = actor(O[idx])
                dist = torch.distributions.Normal(mean, actor.log_std.exp())
                lp = dist.log_prob(A[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * ADV[idx]).mean()
                vl = ((critic(O[idx]) - RET[idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg + 0.5 * vl - 0.001 * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
        with torch.no_grad():
            actor.log_std.clamp_(-2.5, 0.0)

        # Curriculum: sample opponents we do worse against more often.
        games = stats.sum(1) + 1e-6
        score = (stats[:, 0] - stats[:, 1]) / games
        league_w = np.clip(1.0 - score, 0.3, 2.0)
        for item in filter(None, a.boost.split(",")):
            k, f = item.split(":")
            league_w[int(k)] *= float(f)
        n_games = sum(len(b["results"]) for b in batches)
        W = sum(r == 1 for b in batches for _, r, _ in b["results"])
        L = sum(r == -1 for b in batches for _, r, _ in b["results"])
        overall = float(((stats[:, 0] - stats[:, 1]) / games).mean())
        rec = {
            "it": it, "min": round((time.time() - t0) / 60, 1), "games": n_games, "W": int(W), "L": int(L),
            "ep_rew": float(np.concatenate([b["rew"] for b in batches]).sum() / max(n_games, 1)),
            "per_opp_net": [round(float(s), 2) for s in score], "std": actor.log_std.exp().tolist(),
        }
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        state = {"actor": actor.state_dict(), "critic": critic.state_dict(), "it": it}
        torch.save(state, a.out / "last.pt")
        if it >= 10 and overall > best:
            best = overall
            torch.save(state, a.out / "best.pt")
    for pipe in pipes:
        pipe.send(None)


if __name__ == "__main__":
    main()
