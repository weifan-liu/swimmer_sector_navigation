"""Environment construction for target-task navigation."""

import numpy as np

from env_swimmer2d import Swimmer2DEnv
from swimmer2d import Swimmer2DParams


def make_navigation_env(testing: bool = False, init_heading=None, eta=1.0, legacy_observation=False,
             observation_node_count=None, amplitude=0.10, dt=5e-4, decision_duration=None):
    return Swimmer2DEnv(
        legacy_observation=legacy_observation,
        observation_node_count=observation_node_count,
        length_stage="evaluation" if testing else "training",
        target=(-1,-1.5),
        amp_grid=np.array([amplitude]),
        sigma_grid=2 * np.pi * np.array([2, 3, 4]),
        alpha_grid=[-0.025, -0.02, -0.01, 0, 0.01, 0.02, 0.025],
        directions=(-1, 1),
        max_steps=500,
        success_radius=0.3,
        params=Swimmer2DParams(
            S_T=75.0,
            S_C=0.05,
            Amp=amplitude,
            sigma=8*np.pi,
            N=21,
            T=0.25,
            dt=dt,
            decision_duration=decision_duration,
            eta=eta,
            alpha=0.0
        ),
        random_init_direction=testing,
        random_init_heading=False,
        init_heading=init_heading,
    )
