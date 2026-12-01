# PPO config sweep on AWS

The instance rebuilds everything from public sources plus a ~17 KB bundle:
kit `picsoung/duckfight-sumo` at commit 14c0860, baselines via `fetch-baselines`,
and the league ONNX files regenerated from their published commander parameters
(checked bit-identical outputs against the local files).

| Config | Init | Shaping | Timeout penalty | Decision period |
|---|---|---|---|---|
| A-base | BC clone of smart-v3 | 2.0 | 0.1 | 0.1 s |
| B-winseek | BC clone | 0.5 | 0.5 | 0.1 s |
| C-fast | BC clone | 2.0 | 0.1 | 0.04 s |
| D-scratch | random, std 0.6 | 2.0 | 0.3 | 0.1 s |

Steps (operator with AWS credentials, see board note `decisions/aws-gpu`):

1. `bash ppo/aws/make_bundle.sh` → `ppo/aws/bundle.b64`
2. Launch the largest g5 the G-vCPU quota allows (g5.16xlarge = 64 vCPU), tags Project=duckfight.
3. SSM: `mkdir -p /opt/bundle && cd /opt/bundle && echo '<bundle.b64>' | base64 -d | tar xz && nohup bash remote_sweep.sh 80 $(( ($(nproc)-4)/4 )) > /opt/sweep.log 2>&1 &`
4. After ~85 min: SSM `bash /opt/bundle/remote_finish.sh`, then copy back `/opt/duck/sweep-artifacts.tgz`
   as base64 in chunks (`base64 -w0 … | cut -c START-END`), into `ppo/aws/results/`.
5. Terminate the instance.

Selection uses seeds 301-306 only. Seeds 601-610 stay sealed for the final comparison.
