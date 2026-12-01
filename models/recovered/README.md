# Recovered DuckFight policies

The standalone ONNX files include the commander and frozen walker. Load them in DuckFight using the file tactic. Each takes a 72-value observation and returns 14 joint actions.

| ONNX policy | Source checkpoint | Training ring radius |
| --- | --- | --- |
| [grpo-G1-v3-kl-it2.onnx](grpo-G1-v3-kl-it2.onnx) | [grpo-G1-v3-kl-it2.pt](grpo-G1-v3-kl-it2.pt) | 0.5 m |
| [grpo-G2-v3-nokl-it2.onnx](grpo-G2-v3-nokl-it2.onnx) | [grpo-G2-v3-nokl-it2.pt](grpo-G2-v3-nokl-it2.pt) | 0.5 m |
| [ppo-v4a-it58.onnx](ppo-v4a-it58.onnx) | [ppo-v4a-it58.pt](ppo-v4a-it58.pt) | 0.5 m |
| [ppo-v4b-it58.onnx](ppo-v4b-it58.onnx) | [ppo-v4b-it58.pt](ppo-v4b-it58.pt) | 0.5 m |
