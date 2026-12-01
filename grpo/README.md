# GRPO sumo commander (experiment)

Critic-free alternative to `ppo/`, same commander (17 → 64 → 64 → 3) on top of the frozen
`alpha_walking` walker, same checkpoint format, so `ppo/export_ppo.py` and
`ppo/league_eval.py` work unchanged.

- `reward.py`: `WinEnv`, the win-maximising reward. Terminal +1 win / −1 loss / −0.3 draw
  (draws burn one of five rounds in first-to-two). Optional potential shaping done right:
  `c·(γΦ(s') − Φ(s))` with Φ(terminal) = 0, so it cannot rank a draw above a win.
- `train_grpo.py`: groups of G episodes from the same seed, opponent and side (the kit is
  deterministic per seed, checked), advantage = group-normalised return, DAPO clip
  0.2/0.28, zero-variance groups dropped, optional k3 KL to the starting policy.
- `aws/`: bundle + remote scripts (3 configs in parallel on one 48-vCPU instance).
- `init/`: actor-only starting checkpoints (ppo-v3-ck1, ppo-v1-it176, BC of smart-v3).
- `etat-de-lart.html`: state-of-the-art write-up (PPO for competitive physical agents,
  what applies to DuckFight, reward, GRPO design).

```bash
cd grpo
python train_grpo.py --init init/ppo-v3-ck1.pt --out runs/g1 --workers 7 --group 8 --minutes 60
python ../ppo/export_ppo.py runs/g1/best.pt runs/g1.onnx
python ../ppo/league_eval.py runs/g1.onnx --seeds 301-306
```
Selection on seeds 301-306 only; 601-610 stay sealed.
