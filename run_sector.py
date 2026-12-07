"""Train or adapt one method on the shared random-target sector task."""
from sector_experiment import run_experiment

if __name__ == "__main__":
    run_experiment(None, sector_default=True)
