#!/usr/bin/env bash
#SBATCH --job-name=comp429-gpu-test
#SBATCH --account=ai
#SBATCH --partition=ai
#SBATCH --qos=ai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:ampere_a40:1
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
./scripts/hpc-shell pytest -v test_triton.py test_cutile.py
