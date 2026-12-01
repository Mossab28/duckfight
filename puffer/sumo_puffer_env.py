"""Gymnasium adapter for the canonical :mod:`ppo.sumo_env` environment.

There is deliberately no physics or reward code here: this is only the API
translation needed by PufferLib's Gymnasium emulation/vectorization layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ppo") not in sys.path:
    sys.path.insert(0, str(ROOT / "ppo"))
from sumo_env import ACT_HIGH, ACT_LOW, OBS_DIM, SumoEnv  # noqa: E402


class SumoPufferEnv(gym.Env):
    """One commander-controlled duck, with the official SumoEnv underneath."""

    metadata = {"render_modes": []}

    def __init__(self, **sumo_kwargs):
        self.sumo = SumoEnv(**sumo_kwargs)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        # SumoEnv consumes *raw* Normal samples and applies tanh internally.
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        obs = self.sumo.reset(seed=seed, opponent=options.get("opponent"), side=options.get("side"))
        return obs, {}

    def step(self, action):
        obs, reward, terminated, info = self.sumo.step(action)
        return obs, float(reward), bool(terminated), False, info

    def close(self):
        # Duel owns MuJoCo data; the kit has no explicit close API.
        pass


def make_env(**kwargs):
    """Pickleable constructor used by PufferLib Multiprocessing."""
    return SumoPufferEnv(**kwargs)
