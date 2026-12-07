"""Validate a suite source cache and print its checkpoint path."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("method")
    parser.add_argument("seed", type=int)
    parser.add_argument("scope")
    args = parser.parse_args()

    try:
        data = json.loads((args.folder / "experiment_config.json").read_text(encoding="utf-8"))
        settings = data["arguments"]
        name = data["init_checkpoint"]
        allowed_names = {
            f"{args.scope}_init_normalized_time_45d.pth",
            f"{args.scope}_init_cos_goal_45d.pth",
        }
        expected = dict(source_seed=args.seed, meta_iters=4, meta_batch_size=4,
                        source_rollout_steps=512, source_steps_per_task=5120,
                        batch_size=128, num_grids=16, observation_nodes=21,
                        amplitude=0.08, dt=1e-4, eta_tasks=False)
        if (data.get("method") != args.method
                or data.get("observation_version") != "full21_goal_normalized_time_v1"
                or data.get("observation_time_reference") != 375.0
                or data.get("source_environment_steps") != 81920
                or name not in allowed_names
                or any(settings.get(key) != value for key, value in expected.items())):
            raise ValueError("metadata does not match suite defaults")
        checkpoint = args.folder / name
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Incomplete or incompatible source cache in {args.folder}: {exc}")
    print(checkpoint)


if __name__ == "__main__":
    main()
