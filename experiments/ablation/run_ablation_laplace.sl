#!/bin/bash -e
#SBATCH --job-name=sird_abl_lap
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --array=1-50
#SBATCH --time=06:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID"
python run_ablation.py --profile "laplace" --enable_slurm_array > /dev/null
