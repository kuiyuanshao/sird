#!/bin/bash -e
#SBATCH --job-name=sird_ablation
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --array=1-50
#SBATCH --time=1-00:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID"

PROFILES=("bootstrap" "dropout" "swag" "laplace")

for CURRENT_TASK in "${PROFILES[@]}"; do
    echo "Running Python Tuning for: $CURRENT_TASK"
    python run_ablation.py --profile $CURRENT_TASK --enable_slurm_array > /dev/null
done