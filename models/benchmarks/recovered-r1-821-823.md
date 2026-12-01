# DuckFight 1 m benchmark

Each policy faced Alpha and Velstand with five tactics each, plus Rookie using its own policy. Seeds 821–823 were played from both sides with a 30-second limit. Each model played 66 bouts, for 264 total. All four models were trained at a 0.5 m radius. The evaluator was picsoung/duckfight-sumo at revision 14c08608.

| Model | Wins | Losses | Draws | Win rate |
| --- | ---: | ---: | ---: | ---: |
| [GRPO G1 (KL)](../recovered/grpo-G1-v3-kl-it2.onnx) | 22 | 0 | 44 | 33.3% |
| [GRPO G2 (no KL)](../recovered/grpo-G2-v3-nokl-it2.onnx) | 18 | 0 | 48 | 27.3% |
| [PPO v4a](../recovered/ppo-v4a-it58.onnx) | 18 | 0 | 48 | 27.3% |
| [PPO v4b](../recovered/ppo-v4b-it58.onnx) | 17 | 0 | 49 | 25.8% |

The first parallel run recorded an opponent inference timeout in PPO v4b versus Velstand/counter. The complete matchup was rerun in isolation and produced six draws. The raw report retains the original fault.

## Results by opponent

Each cell gives wins/losses/draws for the model at the top of the column.

| Opponent and tactic | GRPO G1 (KL) | GRPO G2 (no KL) | PPO v4a | PPO v4b |
| --- | ---: | ---: | ---: | ---: |
| Alpha / pressure | 1/0/5 | 0/0/6 | 0/0/6 | 0/0/6 |
| Alpha / counter | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |
| Alpha / chase | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |
| Alpha / retreat | 6/0/0 | 6/0/0 | 6/0/0 | 6/0/0 |
| Alpha / idle | 6/0/0 | 5/0/1 | 3/0/3 | 4/0/2 |
| Velstand / pressure | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |
| Velstand / counter | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |
| Velstand / chase | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |
| Velstand / retreat | 6/0/0 | 6/0/0 | 6/0/0 | 6/0/0 |
| Velstand / idle | 3/0/3 | 1/0/5 | 3/0/3 | 1/0/5 |
| Rookie / file | 0/0/6 | 0/0/6 | 0/0/6 | 0/0/6 |

## GRPO G2 follow-up after contact

The opponent tilted more than 60° from upright for at least 0.2 consecutive seconds after first contact in 4 of 66 bouts. Of those bouts, 0 ended in a G2 ring-out win, 0 in a G2 loss and 4 in a draw. This measures opponent posture. Identifying individual kicks would require replay inspection.

[Per-bout results](recovered-r1-821-823.json) · [G2 posture measurements](grpo-nokl-falls-r1-821-823.json)
