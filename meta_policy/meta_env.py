"""Counterfactual data collection for a tactical DuckFight commander.

The learner never switches complete 14-joint policies.  It selects among a
small set of high-level commanders, all of which drive the same frozen
``alpha_walking`` policy.  That keeps gait phase, action history and policy
normalisation continuous when the tactical choice changes.
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(
    os.environ.get("DUCKFIGHT_PROJECT_ROOT", Path(__file__).resolve().parents[1])
).resolve()
KIT = Path(os.environ.get("DUCKFIGHT_KIT", PROJECT_ROOT / "duckfight-sumo")).resolve()
if not (KIT / "src" / "duckfight").is_dir():
    raise RuntimeError(
        f"DuckFight kit not found at {KIT}. Set DUCKFIGHT_PROJECT_ROOT or DUCKFIGHT_KIT."
    )
sys.path.insert(0, str(KIT / "src"))

from duckfight.config import CONTROL_DT, Rules, robot_directory
from duckfight.engine import Duel
from duckfight.evaluation import evaluate as _evaluate
from duckfight.policy import PolicySpec, load_policy
from duckfight.scene import build_arena

evaluate = _evaluate

POLICIES = KIT / "policies"
WALKER = POLICIES / "alpha_walking.onnx"
HOLD = 5  # 100 ms between tactical decisions at the official 50 Hz control rate.
FEATURE_INDEX = tuple(range(61, 72)) + (3, 4, 5, 0, 1, 2)
FEATURE_SCALE = np.array([1.0] * 14 + [0.25] * 3, dtype=np.float32)

# Opponents are frozen for collection.  The gate is deliberately not labelled
# against a simultaneously-learning opponent.
LEAGUE = (
    ("alpha_walking.onnx", "pressure"),
    ("alpha_walking.onnx", "chase"),
    ("velstand.onnx", "counter"),
    ("rookie-starter.onnx", "file"),
    ("my-first-sumo.onnx", "file"),
    ("trained-v1.onnx", "file"),
    ("smart-v3.onnx", "file"),
)


@dataclass(frozen=True)
class Expert:
    name: str
    speed: float
    turn_gain: float
    turn_limit: float
    edge_margin: float
    alignment_floor: float
    push_bias: float
    lead_time: float
    charge_speed: float
    charge_distance: float


# Expert 0 is the validated smart-v3 commander.  The others trade aggression,
# anticipation and edge safety; the counterfactual oracle decides which one is
# locally useful instead of assigning hand-written state labels.
EXPERTS = (
    Expert(
        "smart-v3",
        0.4012174251,
        2.2425935887,
        1.0451058283,
        0.0983495623,
        0.3063746205,
        0.0,
        0.0975115520,
        0.5225665997,
        0.1581715166,
    ),
    Expert("charger", 0.52, 2.8, 1.2, 0.075, 0.08, 0.16, 0.24, 0.60, 0.32),
    Expert("guardian", 0.32, 2.5, 1.1, 0.20, 0.30, 0.02, 0.05, 0.46, 0.15),
    Expert("interceptor", 0.40, 3.5, 1.5, 0.12, 0.0, 0.10, 0.50, 0.58, 0.25),
)


def feature_vector(obs: np.ndarray) -> np.ndarray:
    """The exact 17 features later baked into the submitted ONNX graph."""
    return np.asarray(obs[list(FEATURE_INDEX)] * FEATURE_SCALE, dtype=np.float32)


def scripted_command(obs: np.ndarray, expert: Expert) -> np.ndarray:
    """Numpy equivalent of the smart commander graph for one tactical expert."""
    x, y, vx, vy = (float(obs[i]) for i in (61, 62, 63, 64))
    cx, cy, margin = (float(obs[i]) for i in (67, 68, 69))
    ox, oy = x + vx * expert.lead_time, y + vy * expert.lead_time
    dx, dy = ox - cx, oy - cy
    dn = float(np.sqrt(dx * dx + dy * dy + 1e-8))
    px = ox + dx / dn * expert.push_bias
    py = oy + dy / dn * expert.push_bias
    tx, ty = (cx, cy) if margin < expert.edge_margin else (px, py)
    turn = np.clip(
        ty * expert.turn_gain / (abs(tx) + 0.1),
        -expert.turn_limit,
        expert.turn_limit,
    )
    behind = tx < 0
    if behind:
        turn = expert.turn_limit if ty >= 0 else -expert.turn_limit
    dist = float(np.sqrt(tx * tx + ty * ty + 1e-8))
    alignment = tx / dist
    forward = expert.speed * np.clip(alignment, expert.alignment_floor, 1.0)
    opponent_distance = float(np.sqrt(x * x + y * y + 1e-8))
    if (
        not behind
        and margin >= expert.edge_margin
        and opponent_distance < expert.charge_distance
        and alignment > 0.8
    ):
        forward = expert.charge_speed
    if behind:
        forward = 0.0
    return np.array([forward, 0.0, turn], dtype=np.float32)


def blended_command(obs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    commands = np.stack([scripted_command(obs, expert) for expert in EXPERTS])
    return np.asarray(weights, dtype=np.float32) @ commands


def _session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class CommandedWalker:
    """A 72-input policy whose high-level command is controlled by the collector."""

    def __init__(self, template):
        self.width = 72
        self.home = template.home
        self.scale = template.scale
        self.identity = template.identity.copy()
        self.identity["contract"] = "sumo_v1"
        self.session = _session(WALKER)
        self.input_name = self.session.get_inputs()[0].name
        self.command = np.zeros(3, dtype=np.float32)

    def act(self, obs):
        commands = np.zeros(13, dtype=np.float32)
        commands[:3] = self.command
        walker_obs = np.concatenate([obs[:48], commands])[None].astype(np.float32)
        return self.session.run(None, {self.input_name: walker_obs})[0][0]


@dataclass
class Snapshot:
    data: mujoco.MjData
    elapsed: float
    last_actions: np.ndarray
    prev_vel: list[np.ndarray]
    servo_state: list[dict]
    referee_ticks: list[int]
    metrics: dict
    contact_ticks: int
    command: np.ndarray
    frictionloss: np.ndarray
    damping: np.ndarray


class CounterfactualDuel:
    """One official duel with exact save/restore for short expert rollouts."""

    def __init__(self, radius=0.5, time_limit=15.0, league=LEAGUE):
        self.rules = Rules(
            radius=radius,
            time_limit=time_limit,
            max_rounds=1,
            wins_to_take_match=1,
        )
        self.arena = build_arena(robot_directory(), self.rules)
        template = load_policy(PolicySpec(str(POLICIES / "smart-v3.onnx")))
        self.me = CommandedWalker(template)
        self.league = tuple(league)
        self.opponents = [
            load_policy(PolicySpec(str(POLICIES / filename), tactic))
            for filename, tactic in self.league
        ]
        self.duel = None
        self.elapsed = 0.0
        self.side = 0
        self.opponent_index = 0

    def reset(self, seed: int, opponent: int, side: int):
        self.side = int(side)
        self.opponent_index = int(opponent)
        policies = [None, None]
        policies[self.side] = self.me
        policies[1 - self.side] = self.opponents[self.opponent_index]
        strategies = ["file", "file"]
        strategies[1 - self.side] = self.league[self.opponent_index][1]
        self.me.command[:] = 0
        self.duel = Duel(self.arena, policies, strategies, self.rules, int(seed))
        for _ in range(round(self.rules.settle / CONTROL_DT)):
            verdict, _, _ = self.duel.step(0.0, fighting=False)
            if verdict is not None:
                raise RuntimeError(f"settling failed: {verdict.reason}")
        self.duel.data.time = 0
        self.elapsed = 0.0
        return self.observation()

    def observation(self) -> np.ndarray:
        return self.duel.observation(self.side, self.elapsed, True)

    def radii(self) -> tuple[float, float]:
        own_robot = self.arena.robots[self.side]
        opp_robot = self.arena.robots[1 - self.side]
        own_xy = self.duel.data.qpos[own_robot.free : own_robot.free + 2]
        opp_xy = self.duel.data.qpos[opp_robot.free : opp_robot.free + 2]
        return float(np.hypot(*own_xy)), float(np.hypot(*opp_xy))

    def potential(self) -> float:
        own_radius, opponent_radius = self.radii()
        return (opponent_radius - own_radius) / self.rules.radius

    def snapshot(self) -> Snapshot:
        copied = mujoco.MjData(self.duel.model)
        mujoco.mj_copyData(copied, self.duel.model, self.duel.data)
        servo_state = []
        for servo in self.duel.servos:
            servo_state.append(
                {
                    "prev_tau": servo.prev_tau.copy(),
                    "targets": None
                    if servo.targets is None
                    else [target.copy() for target in servo.targets],
                    "rng": copy.deepcopy(servo.rng.bit_generator.state),
                }
            )
        return Snapshot(
            data=copied,
            elapsed=self.elapsed,
            last_actions=self.duel.last_actions.copy(),
            prev_vel=[value.copy() for value in self.duel.prev_vel],
            servo_state=servo_state,
            referee_ticks=list(self.duel.referee.outside_ticks),
            metrics=copy.deepcopy(self.duel.metrics),
            contact_ticks=self.duel.contact_ticks,
            command=self.me.command.copy(),
            frictionloss=self.duel.model.dof_frictionloss.copy(),
            damping=self.duel.model.dof_damping.copy(),
        )

    def restore(self, snapshot: Snapshot) -> None:
        mujoco.mj_copyData(self.duel.data, self.duel.model, snapshot.data)
        self.elapsed = snapshot.elapsed
        self.duel.last_actions[:] = snapshot.last_actions
        self.duel.prev_vel = [value.copy() for value in snapshot.prev_vel]
        self.duel.referee.outside_ticks[:] = snapshot.referee_ticks
        self.duel.metrics = copy.deepcopy(snapshot.metrics)
        self.duel.contact_ticks = snapshot.contact_ticks
        self.me.command[:] = snapshot.command
        self.duel.model.dof_frictionloss[:] = snapshot.frictionloss
        self.duel.model.dof_damping[:] = snapshot.damping
        for servo, state in zip(self.duel.servos, snapshot.servo_state, strict=True):
            servo.prev_tau = state["prev_tau"].copy()
            servo.targets = (
                None
                if state["targets"] is None
                else [target.copy() for target in state["targets"]]
            )
            servo.rng.bit_generator.state = copy.deepcopy(state["rng"])

    def step_expert(self, expert_index: int):
        self.me.command[:] = scripted_command(
            self.observation(), EXPERTS[int(expert_index)]
        )
        verdict = None
        for _ in range(HOLD):
            verdict, self.elapsed, detail = self.duel.step(self.elapsed)
            if verdict is not None:
                return verdict, detail
        return None, None

    def score_expert(self, expert_index: int, horizon: int) -> float:
        """Score one expert from the current state without retaining its trajectory."""
        start_potential = self.potential()
        verdict = None
        for decision in range(horizon):
            verdict, _ = self.step_expert(expert_index)
            if verdict is not None:
                if verdict.reason == "simulation_fault":
                    return -20.0
                if verdict.winner == self.side:
                    return 10.0 + (horizon - decision) / horizon
                if verdict.winner is None:
                    return -0.1
                return -10.0 - (horizon - decision) / horizon
        own_radius, _ = self.radii()
        progress = self.potential() - start_potential
        safety = np.clip((self.rules.radius - own_radius) / self.rules.radius, -1, 1)
        return float(3.0 * progress + 0.10 * self.potential() + 0.05 * safety)


def expert_dicts() -> list[dict]:
    return [asdict(expert) for expert in EXPERTS]
