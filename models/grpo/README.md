# GRPO commanders

## Models trained on a 0.5 m ring

Critic-free GRPO (grpo/train_grpo.py) fine-tuned from ppo-v3-ck1, 30 min on a g4dn.12xlarge,
kit league (alpha_walking and velstand x pressure/counter/chase/retreat/idle, rookie, smart-v3),
**ring radius 0.5 m**. Reward: +1 win, -1 loss, -0.3 draw (grpo/reward.py), no shaping.

| file | run | score, 0.5 m, seeds 301-306, 12 opponents x 2 sides (W/L/D, net) |
|---|---|---|
| grpo-G1-v3-kl-r05-best.onnx | KL beta 0.02, best smoothed iter | 117/3/24, +114 |
| grpo-G1-v3-kl-r05-last.onnx | KL beta 0.02, last iter | 117/7/20, +110 |
| grpo-G2-v3-nokl-r05-best.onnx | no KL, best smoothed iter | 110/2/32, +108 |
| grpo-G2-v3-nokl-r05-last.onnx | no KL, last iter | 110/2/32, +108 |
| (reference) ppo-v3-ck1 | starting policy | 117/4/23, +113 |

None clearly beats ppo-v3-ck1 at 0.5 m. Not evaluated at 1 m yet (team rule: 1 m from now on).
Per-opponent detail: grpo-r05-301-306.json. Seeds 601-610 untouched.

## Models trained on a 1 m ring

| Model | Best checkpoint | Last checkpoint |
| --- | --- | --- |
| G4, shaping without KL | [Iteration 14](grpo-G4-1m-shape-best.onnx) | [Iteration 18](grpo-G4-1m-shape-last.onnx) |
| G5, shaping with KL | [Iteration 16](grpo-G5-1m-kl-best.onnx) | [Iteration 18](grpo-G5-1m-kl-last.onnx) |

[Compare the 0.5 m and 1 m training runs in the 0.5 m arena](../benchmarks/grpo-ppo-r05-301-306.md).
