#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --job-name=p4-stability
#SBATCH --time=00:05:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=256M
set -euo pipefail

# Submit from this directory with: sbatch stability_check.sbatch
cd "${SLURM_SUBMIT_DIR:-$PWD}"
python3 stability_check.py
