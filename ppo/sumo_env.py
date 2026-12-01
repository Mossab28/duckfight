"""Sumo environment for training a neural commander on top of the frozen kit walker.

The learner controls [forward, lateral, turn] every ``HOLD`` control steps (0.1 s).
Those commands feed the frozen ``alpha_walking`` policy exactly as the exported
ONNX graph will (proprio obs[0:48] + 13 command slots), so training and the
submitted file run the same controller. Physics, observations and the referee
are the kit's own ``Duel`` class.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

# One thread per ONNX session: training runs many simulator processes side by side,
# and onnxruntime's default thread pool oversubscribes the CPU.
_Session = ort.InferenceSession


def _single_thread_session(path_or_bytes, sess_options=None, *args, **kwargs):
    options = sess_options or ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return _Session(path_or_bytes, options, *args, **kwargs)


ort.InferenceSession = _single_thread_session

from duckfight.config import CONTROL_DT, Rules, robot_directory
from duckfight.engine import Duel
from duckfight.policy import PolicySpec, load_policy
from duckfight.scene import build_arena

KIT = Path(__file__).resolve().parents[1] / "duckfight-sumo"
POLICIES = KIT / "policies"
WALKER = POLICIES / "alpha_walking.onnx"
HOLD = 5  # control steps per commander decision (5 * 20 ms = 0.1 s)
OBS_DIM = 17
ACT_LOW = np.array([-0.3, -0.3, -1.2], dtype=np.float32)
ACT_HIGH = np.array([0.6, 0.3, 1.2], dtype=np.float32)

# (file, tactic) opponents. Ordered roughly by difficulty.
LEAGUE = [
    ("alpha_walking.onnx", "pressure"),
    ("alpha_walking.onnx", "chase"),
    ("velstand.onnx", "counter"),
    ("rookie-starter.onnx", "file"),
    ("my-first-sumo.onnx", "file"),
    ("trained-v1.onnx", "file"),
    ("smart-v3.onnx", "file"),
]
# DUCK_PBRS=<gamma>: shaping gamma*Phi' - Phi with Phi(terminal)=0, so shaping cannot
# outweigh the win/loss signal (the legacy form telescopes to c*(Phi_T - Phi_0) and can pay
# a dominant timeout about as much as a win). Unset = legacy shaping (ppo-v1..v3).
PBRS_GAMMA = float(os.environ["DUCK_PBRS"]) if os.environ.get("DUCK_PBRS") else None

# DUCK_LEAGUE=kit: train against every policy the kit ships (both walkers x 5 tactics,
# rookie-starter) plus smart-v3, instead of the default 7-opponent league.
if os.environ.get("DUCK_LEAGUE", "") == "kit":
    LEAGUE[:] = [(w, t) for w in ("alpha_walking.onnx", "velstand.onnx")
                 for t in ("pressure", "counter", "chase", "retreat", "idle")]
    LEAGUE += [("rookie-starter.onnx", "file"), ("smart-v3.onnx", "file")]

# Extra frozen opponents (e.g. our own earlier PPO for self-play), comma-separated paths.
for _p in filter(None, os.environ.get("DUCK_EXTRA_OPP", "").split(",")):
    LEAGUE.append((str(Path(_p).resolve()), "file"))


def features(obs: np.ndarray, last_cmd: np.ndarray) -> np.ndarray:
    """Commander input from the 72-wide observation only: the exported graph is stateless."""
    return np.concatenate(
        [
            obs[61:72],  # opponent rel xy, rel vel, heading sin/cos, to-centre, margin, time, upright
            obs[3:6],  # projected gravity (own balance)
            obs[0:3] * 0.25,  # gyro
        ]
    ).astype(np.float32)


def squash(raw: np.ndarray) -> np.ndarray:
    """Map an unbounded action to command range (tanh), same as the ONNX export."""
    return ACT_LOW + (np.tanh(raw) + 1) * 0.5 * (ACT_HIGH - ACT_LOW)


class CommandedWalker:
    """A sumo_v1 policy whose commander is driven from Python."""

    def __init__(self, template):
        self.width = 72
        self.home = template.home
        self.scale = template.scale
        self.identity = template.identity.copy()
        self.session = ort.InferenceSession(str(WALKER), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.cmd = np.zeros(3, dtype=np.float32)

    def act(self, obs):
        command = np.zeros(13, dtype=np.float32)
        command[0:3] = self.cmd
        x = np.concatenate([obs[:48], command])[None].astype(np.float32)
        return self.session.run(None, {self.input_name: x})[0][0]


class SumoEnv:
    def __init__(self, radius=0.5, time_limit=30.0, league=LEAGUE, weights=None, shaping=2.0,
                 hold=HOLD, timeout_penalty=0.1):
        self.hold, self.timeout_penalty = hold, timeout_penalty
        self.rules = Rules(radius=radius, time_limit=time_limit, max_rounds=1, wins_to_take_match=1)
        self.arena = build_arena(robot_directory(), self.rules)
        template = load_policy(PolicySpec(str(POLICIES / "smart-v3.onnx")))
        self.me = CommandedWalker(template)
        self.opponents = [
            load_policy(PolicySpec(str(POLICIES / f), tactic)) for f, tactic in league
        ]
        self.league = league
        self.weights = np.ones(len(league)) / len(league) if weights is None else np.asarray(weights)
        self.shaping = shaping
        self.rng = np.random.default_rng()

    def reset(self, seed=None, opponent=None, side=None):
        if seed is None:
            seed = int(self.rng.integers(10_000, 2**31))
        rng = np.random.default_rng(seed)
        self.opp_index = (
            int(rng.choice(len(self.opponents), p=self.weights / self.weights.sum()))
            if opponent is None
            else opponent
        )
        self.side = int(rng.integers(2)) if side is None else side
        policies = [None, None]
        policies[self.side] = self.me
        policies[1 - self.side] = self.opponents[self.opp_index]
        strategies = ["file", "file"]
        strategies[1 - self.side] = self.league[self.opp_index][1]
        self.me.cmd[:] = 0
        self.duel = Duel(self.arena, policies, strategies, self.rules, seed)
        for _ in range(round(self.rules.settle / CONTROL_DT)):
            verdict, _, _ = self.duel.step(0, fighting=False)
            if verdict:  # extremely rare; treat as a fresh episode
                return self.reset(None, opponent, side)
        self.duel.data.time = 0
        self.elapsed = 0.0
        self.last_cmd = np.zeros(3, dtype=np.float32)
        self.phi = self._potential()
        return features(self._obs(), self.last_cmd)

    def _obs(self):
        return self.duel.observation(self.side, self.elapsed, True)

    def _radii(self):
        robots = self.arena.robots
        own = self.duel.data.qpos[robots[self.side].free : robots[self.side].free + 2]
        opp = self.duel.data.qpos[robots[1 - self.side].free : robots[1 - self.side].free + 2]
        return float(np.hypot(*own)), float(np.hypot(*opp))

    def _potential(self):
        own, opp = self._radii()
        return (opp - own) / self.rules.radius

    def step(self, raw_action):
        cmd = squash(np.asarray(raw_action, dtype=np.float32))
        self.me.cmd[:] = cmd
        self.last_cmd = cmd
        verdict = None
        for _ in range(self.hold):
            verdict, self.elapsed, _ = self.duel.step(self.elapsed)
            if verdict is not None:
                break
        phi = self._potential()
        if PBRS_GAMMA is None:
            reward = self.shaping * (phi - self.phi)
        elif verdict is not None:  # proper potential-based shaping: Phi(terminal) = 0
            reward = -self.shaping * self.phi
        else:
            reward = self.shaping * (PBRS_GAMMA * phi - self.phi)
        self.phi = phi
        info = {}
        if verdict is not None:
            info = {"reason": verdict.reason, "opponent": self.opp_index}
            if verdict.winner == self.side:
                reward += 1.0
                info["result"] = 1
            elif verdict.winner is None:
                info["result"] = 0
            else:
                reward -= 1.0
                info["result"] = -1
            # timeout: small penalty so the learner prefers to try to win
            if verdict.reason == "timeout":
                reward -= self.timeout_penalty
            return np.zeros(OBS_DIM, dtype=np.float32), reward, True, info
        return features(self._obs(), self.last_cmd), reward, False, info


if __name__ == "__main__":
    import time

    env = SumoEnv()
    t = time.time()
    obs = env.reset(seed=1, opponent=0)
    steps, done = 0, False
    while not done:
        obs, r, done, info = env.step(np.array([0.5, 0.0, 0.0]))
        steps += 1
    dt = time.time() - t
    print(f"{steps} decisions in {dt:.2f}s -> {steps * HOLD / dt:.0f} control steps/s", info)
