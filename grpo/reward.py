"""Win-maximising reward for the sumo commander (shared by GRPO, usable by PPO).

Why a new reward
----------------
Tournament rules (kit docs/RULES.md): first to two wins, at most five rounds, draws do
not score, and a match where nobody reaches two wins is a draw *even at 1:0*. So:

* a round won is worth +1, a round lost -1 (zero-sum, symmetric);
* a draw (timeout or simultaneous ring-out) is NOT neutral: it burns one of five rounds
  and makes a drawn match more likely. We give it ``-draw_penalty`` (default 0.3);
* nothing else changes the optimum.

The previous PPO shaping ``c * (phi(s') - phi(s))`` with phi = (r_opp - r_self) / R
was missing two things from Ng et al. (1999):
  1. the discount: F = gamma * phi(s') - phi(s);
  2. phi(terminal) = 0.
Without (2) the shaping sums to ``c * (phi_T - phi_0)``. With c = 2 a timeout where the
opponent stands on the line and we stand in the centre earns about +2, more than a win
(+1). The learner can then prefer "pin and wait" over "push out", which is consistent
with the high draw counts we measured (27/84 for ppo-v1). With phi(terminal) = 0 the
shaping telescopes to -phi(s0) ~ 0 (symmetric start), so it only guides exploration
and leaves the win/loss/draw ranking intact.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "ppo"):
    if (candidate / "sumo_env.py").exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from sumo_env import OBS_DIM, SumoEnv, features, squash  # noqa: E402


def outcome_reward(result: int, reason: str, draw_penalty: float = 0.3) -> float:
    """Terminal reward from the referee verdict: +1 win, -1 loss, -draw_penalty draw."""
    if result == 1:
        return 1.0
    if result == -1:
        return -1.0
    return -draw_penalty


class WinEnv(SumoEnv):
    """SumoEnv with the win-maximising reward.

    ``shaping`` is the weight c of a correct potential-based term
    F = gamma * phi(s') - phi(s), phi(terminal) = 0. Set it to 0 for pure outcome
    reward (what GRPO uses by default; it does not need dense credit assignment).
    """

    def __init__(self, *args, draw_penalty: float = 0.3, gamma: float = 0.99, shaping: float = 0.0, **kw):
        super().__init__(*args, shaping=shaping, **kw)
        self.draw_penalty, self.gamma = draw_penalty, gamma

    def step(self, raw_action):
        cmd = squash(np.asarray(raw_action, dtype=np.float32))
        self.me.cmd[:] = cmd
        self.last_cmd = cmd
        verdict = None
        for _ in range(self.hold):
            verdict, self.elapsed, _ = self.duel.step(self.elapsed)
            if verdict is not None:
                break
        if verdict is None:
            phi = self._potential()
            reward = self.shaping * (self.gamma * phi - self.phi)
            self.phi = phi
            return features(self._obs(), self.last_cmd), reward, False, {}
        if verdict.winner == self.side:
            result = 1
        elif verdict.winner is None:
            result = 0
        else:
            result = -1
        reward = self.shaping * (0.0 - self.phi) + outcome_reward(result, verdict.reason, self.draw_penalty)
        info = {"reason": verdict.reason, "opponent": self.opp_index, "result": result,
                "time": float(self.elapsed)}
        return np.zeros(OBS_DIM, dtype=np.float32), reward, True, info
