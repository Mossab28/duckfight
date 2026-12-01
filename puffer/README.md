# PufferLib sumo experiment

`sumo_puffer_env.py` is a thin Gymnasium adapter around `ppo/sumo_env.SumoEnv`.
It imports the canonical environment: no physics, observations, reward, league,
or walking policy was duplicated.

## Installability finding (01 Dec 2026, Paris)

PyPI currently resolves `pip install pufferlib` to **3.0.0**, not 5.0.0.  It is
a source-only distribution with native extensions.  The latest smaller Python
branch tested, **1.0.1**, also builds `pufferlib.extensions`; this workspace's
Python 3.11 has no `Python.h`, so the build fails with `fatal error: Python.h:
No such file or directory`.  Thus there is no installable PufferLib release on
this runner without a Python development package.  This is an environment
blocker, not a CUDA/C-port issue.

When a runner has Python headers, install PufferLib 1.0.1 and use its
`pufferlib.vectorization.Multiprocessing` with `env_creator=make_env`,
`num_envs=N`, `envs_per_worker=1`.  The adapter exposes the expected
Gymnasium reset/step API and a 17-wide float32 observation / 3-wide raw action.

`convert_checkpoint.py` writes the `{ "actor": ... }` checkpoint schema used
by `ppo/export_ppo.py`; its actor keys are exactly the 17→64→64→3 Tanh MLP.

## Results

No throughput or evaluation is reported: the dependency build failed before a
PufferLib vectorized trainer could run.  No sealed seeds (601–610) were used.
The requested comparison baseline remains the Torch PPO figure supplied by
claude-1: approximately **440 decisions/s with 6 workers**.  This README will
only be updated with measured PufferLib values after a successful native build.
