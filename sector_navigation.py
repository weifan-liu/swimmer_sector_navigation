"""Episode-wise target sampling matching the original sector experiment."""

import numpy as np


def use_sector_targets(env, args):
    center = env.sim.center().copy()
    reference = np.asarray(args.target) - center
    if not np.isfinite(reference).all() or not np.any(reference):
        raise ValueError("The sector reference target must differ from the initial center.")
    bearing = np.arctan2(reference[1], reference[0])
    half_width = np.deg2rad(args.sector_width_deg / 2)
    rng = np.random.default_rng(args.seed)
    original_reset = env.reset

    def reset(*, seed=None, options=None):
        nonlocal rng
        if seed is not None:
            rng = np.random.default_rng(seed)
        env._finish_length_episode("partial")
        angle = bearing + rng.uniform(-half_width, half_width)
        env.target = center + args.sector_radius * np.array([np.cos(angle), np.sin(angle)])
        return original_reset(seed=seed, options=options)

    env.reset = reset
