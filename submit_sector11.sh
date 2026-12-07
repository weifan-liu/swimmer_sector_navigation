#!/usr/bin/env bash
#SBATCH --job-name=swimmer-sector11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --output=sector11_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
exec bash run_sector_suite.sh
