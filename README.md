# Filament swimmer sector navigation

This package runs eleven navigation methods with the same adaptive swimmer
simulator and normalized-time observations. Python 3.10 or newer is required.
Install the dependencies in a dedicated environment with
`python -m pip install -r requirements.txt`. Use a CUDA-enabled PyTorch build
for GPU runs. The supplied batch launcher uses Bash and `flock` on Linux.

## Run the experiments

From this directory, use one of these commands.

```bash
bash run_sector_suite.sh
sbatch submit_sector11.sh
```

Each command runs all eleven methods sequentially for one seed pair.
The default sector has a **total width of 45 degrees**, extending 22.5 degrees
on each side of its centerline. The reference point is `(-1, -1.5)`, and the
target sampling radius is 2. Other suite defaults are source seed 0,
adaptation seed 42, evaluation base seed 10000, CUDA adaptation, 300
adaptation episodes, 40 evaluation episodes, a 750-decision limit, and
zero initial centroid perturbation in evaluation. The source suite uses
four rounds, four tasks per round, and 5,120 environment steps per task.
The simulator holds each selected waveform over 0.5 simulation time units.

```bash
SOURCE_SEED=1 ADAPT_SEED=43 TARGET_X=2 TARGET_Y=1.5 \
  bash run_sector_suite.sh

python run_sector.py --method reptile_actor_critic --device cuda \
  --out runs/full_reptile
```

Use `DEVICE=cpu` for local CPU adaptation or `CONDA_ENV` and optional
`CONDA_SH` for launcher-managed environment activation. Set
`SECTOR_WIDTH_DEG`, `TARGET_X`, `TARGET_Y`, `SECTOR_RADIUS`,
`ADAPT_EPISODES`, `TEST_EPISODES`, or `TEST_CENTER_RADIUS` to override
suite defaults. For single-method options run `python run_sector.py --help`.
The reference point sets the central bearing relative to the reference
centroid. Sampled targets lie on the specified circular arc.

## Methods

| CLI identifier | Manuscript name |
| --- | --- |
| `reptile_fastkan` | FastKAN-Meta PPO |
| `reptile_ppo` | Reptile Standard PPO |
| `reptile_mlp` | Reptile MLP-PPO |
| `multitask_fastkan` | Multitask FastKAN-PPO |
| `multitask_ppo` | Multitask Standard PPO |
| `multitask_mlp` | Multitask MLP-PPO |
| `random_fastkan` | FastKAN-PPO |
| `random_mlp` | MLP-PPO |
| `random_vanilla_ppo` | Standard PPO |
| `random_vanilla_dqn` | Standard DQN |
| `reptile_actor_critic` | Reptile FastKAN-PPO (Full) |

The full-network Reptile variant meta-updates and transfers the FastKAN
extractor, actor, and critic. It retains the original serial source-task
implementation. The other Reptile source variants and multitask source
variants use their original four-worker protocols. Each variant has its
own source checkpoint.

## Checkpoints and outputs

The suite validates and reuses source checkpoints under
`runs/sector11_sources_time45/src<seed>/`. Set `SOURCE_ROOT` to an
existing per-seed source directory to reuse a compatible SECTOR10 cache.
The resolver accepts both the historical checkpoint filename and the new
normalized-time filename. Set `OUT_ROOT` to select the suite output
directory, or use the generated default, which includes the seed pair
and job identifier.

```bash
python evaluate_checkpoint.py --run runs/full_reptile --out runs/full_reptile_retest
```

The run directories contain the experiment configuration, timing summary,
model checkpoints, per-episode returns and solver diagnostics, trajectory
and action arrays for training and evaluation, and final-test physical
metrics. PPO samples actions in evaluation and DQN uses greedy actions.
Use trusted checkpoint files when loading full Stable-Baselines3 models.

## Source layout

- `run_sector.py` and `sector_experiment.py` implement the experiment.
- `source_tasks.py`, `navigation_tasks.py`, and `sector_navigation.py` define task
  construction and sampling.
- `policy_networks.py` defines the feature extractors and parameter matching.
- `filament_mechanics.py`, `swimmer_adaptive.py`, and `swimmer2d.py` implement
  the physical model and adaptive integration.
- `env_swimmer2d.py` and `physical_metrics.py` implement the environment and logs.

The vendored `fastkan.py` retains its original copyright notice. Its Apache
2.0 license is included in `LICENSE-FastKAN`.

The filament mechanics `filament_mechanics.py` is adapted from the Regularized Stokeslet 
implementation from https://github.com/muddin21/RegularizedStokeslet.
