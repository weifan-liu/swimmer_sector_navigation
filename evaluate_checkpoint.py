"""Evaluate an existing normalized-time sector PPO or DQN checkpoint without training."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sector_experiment import (
    DT_MAX, DT_MIN, OBSERVATION_VERSION, SOLVER, TimedDQN, TimedPPO, run_final_evaluation, model_filename,
)


def find_run_config(checkpoint):
    for folder in (checkpoint.parent, checkpoint.parent.parent):
        candidate = folder / "experiment_config.json"
        if candidate.is_file():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Training run directory with experiment_config.json")
    parser.add_argument("--out", type=Path, required=True, help="New evaluation output directory")
    parser.add_argument("--checkpoint", type=Path, help="Saved Stable-Baselines3 PPO or DQN .zip")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--algorithm", choices=("ppo", "dqn"), help="Override checkpoint algorithm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--target", type=float, nargs=2)
    parser.add_argument("--target-eta", type=float)
    parser.add_argument("--target-max-steps", type=int)
    parser.add_argument("--heading-deg", type=float)
    parser.add_argument("--eval-random-heading", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amplitude", "--A", type=float)
    parser.add_argument("--dt", type=float)
    cli = parser.parse_args()

    if cli.run is None and cli.checkpoint is None:
        parser.error("Supply --checkpoint or --run.")
    if cli.episodes is not None and cli.episodes < 1:
        parser.error("--episodes must be positive.")
    if cli.out.exists():
        parser.error(f"Use a new evaluation output directory: {cli.out}")

    config_path = (cli.run / "experiment_config.json" if cli.run is not None
                   else find_run_config(cli.checkpoint))
    settings = dict(
        observation_nodes=21, target=(-1.0, -1.5), target_eta=1.0,
        sector_width_deg=45.0, sector_radius=2.0, test_center_radius=0.0,
        seed=42, target_max_steps=750, heading_deg=180.0, eval_random_heading=False,
        amplitude=0.08, dt=1e-4, eval_seed=10000,
    )
    config = {}
    if config_path is not None:
        if not config_path.is_file():
            parser.error(f"Training configuration not found: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("observation_version") != OBSERVATION_VERSION or config.get("solver") != SOLVER:
            parser.error("The training configuration must use this full21 normalized-time observation and adaptive solver.")
        settings.update(config["arguments"])

    for key in ("target", "target_eta", "target_max_steps", "heading_deg",
                "eval_random_heading", "amplitude", "dt", "eval_seed"):
        value = getattr(cli, key)
        if value is not None:
            settings[key] = value
    args = SimpleNamespace(**settings)
    args.final_test_episodes = (cli.episodes if cli.episodes is not None
                                else settings.get('final_test_episodes', 40))
    if args.target_max_steps < 1 or args.eval_seed < 0:
        parser.error("Use a positive --target-max-steps and a nonnegative --eval-seed.")
    if not DT_MIN <= args.dt <= DT_MAX:
        parser.error(f"--dt must lie in [{DT_MIN:g}, {DT_MAX:g}].")
    if not 0 <= args.amplitude < 1 / (2 * np.pi) - 2 * 0.025:
        parser.error("--amplitude must keep the curvature denominator positive for all actions.")
    if not np.isfinite(args.target).all() or not np.isfinite(args.heading_deg):
        parser.error("Use finite target coordinates and heading.")
    if not np.isfinite(args.target_eta) or args.target_eta <= 0:
        parser.error("--target-eta must be finite and positive.")

    configured_algorithm = config.get("algorithm")
    if cli.algorithm and configured_algorithm and cli.algorithm != configured_algorithm:
        parser.error("--algorithm conflicts with the training configuration.")
    algorithm = cli.algorithm or configured_algorithm or "ppo"
    model_path = cli.checkpoint or cli.run / f"{model_filename(algorithm, 45)}.zip"
    if not model_path.is_file() or model_path.suffix.lower() != ".zip":
        parser.error(f"Supply an existing full model checkpoint (.zip): {model_path}")
    model_class = TimedDQN if algorithm == "dqn" else TimedPPO
    model = model_class.load(model_path, device=cli.device)
    cli.out.mkdir(parents=True, exist_ok=False)
    (cli.out / "evaluation_config.json").write_text(
        json.dumps(dict(checkpoint=str(model_path.resolve()), training_config=config_path, algorithm=algorithm,
                        arguments=vars(args)), indent=2, default=str),
        encoding="utf-8",
    )
    run_final_evaluation(model, args, cli.out, model.num_timesteps)


if __name__ == "__main__":
    main()
