"""Source-task sampling and training configuration."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from env_swimmer2d import Swimmer2DEnv
from swimmer2d import Swimmer2DParams


@dataclass
class SourceTrainingConfig:
    seed: int = 0

    x_min: float = -4
    x_max: float = 4
    y_min: float = -4
    y_max: float = 4

    task_pool_size: int = 8
    meta_batch_size: int = 4

    meta_iters: int = 4

    inner_max_episodes: int = 10

    env_max_steps: int = 600

    inner_rollout_steps: int = 512

    meta_beta: float = 0.2

    learning_rate: float = 1e-4
    batch_size: int = 128
    n_epochs: int = 2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass
class ViscositySourceTrainingConfig(SourceTrainingConfig):
    eta_min: float = 0.5
    eta_max: float = 2.5
    task_pool_size: int = 10
    meta_batch_size: int = 6
    inner_max_episodes: int = 12
    env_max_steps: int = 500


def sample_source_task_pool(config):
    """Draw goals, and optionally viscosities, in the original RNG order."""
    xs = np.random.uniform(config.x_min, config.x_max, size=config.task_pool_size)
    ys = np.random.uniform(config.y_min, config.y_max, size=config.task_pool_size)
    if isinstance(config, ViscositySourceTrainingConfig):
        etas = np.random.uniform(config.eta_min, config.eta_max, size=config.task_pool_size)
        return [(float(x), float(y), float(eta)) for x, y, eta in zip(xs, ys, etas)]
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def make_source_task_env(target: Tuple[float, float],
                         max_steps: int,
                         eta: float = 1.0, observation_node_count=None, amplitude=0.10, dt=5e-4, decision_duration=None) -> Swimmer2DEnv:
    """Create one source-task environment with fixed goal and viscosity."""
    return Swimmer2DEnv(
        target=target,
        observation_node_count=observation_node_count,
        amp_grid=np.array([amplitude]),
        sigma_grid=2 * np.pi * np.array([2, 3, 4]),
        alpha_grid=[-0.025, -0.02, -0.01, 0, 0.01, 0.02, 0.025],
        directions=(-1, 1),
        max_steps=max_steps,
        params=Swimmer2DParams(
            S_T=75.0,
            S_C=0.05,
            Amp=amplitude,
            sigma=8 * np.pi,
            N=21,
            T=0.25,
            dt=dt,
            decision_duration=decision_duration,
            alpha=0.0,
            eta=eta,
        ),
        random_init_direction=False,
        random_init_heading=False,
    )
