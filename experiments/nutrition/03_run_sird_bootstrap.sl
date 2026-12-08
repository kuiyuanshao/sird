#!/bin/bash -e
#SBATCH --job-name=sird_boot_nutri
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --array=1-100
#SBATCH --time=24:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID"

PROFILES=("srs" "rs" "wrs" "sfs" "ods_tail" "neyman_ods" "neyman_inf")

for CURRENT_TASK in "${PROFILES[@]}"; do
    echo "Running for: $CURRENT_TASK"
    python 03_run_simulation_sird_bootstrap.py --profile $CURRENT_TASK --enable_slurm_array > /dev/null
done