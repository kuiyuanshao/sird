#!/bin/bash -e
#SBATCH --job-name=gain_vccc
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --array=1-50
#SBATCH --time=08:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

echo "Job Started. Array Task ID: $SLURM_ARRAY_TASK_ID (10 reps x 7 designs = 70 runs)"

PROFILES=("srs" "rs" "wrs" "sfs" "ods_tail" "neyman_ods" "neyman_inf")

for CURRENT_TASK in "${PROFILES[@]}"; do
    echo "Running for: $CURRENT_TASK"
    python 03_run_simulation_gain.py --profile "$CURRENT_TASK" --enable_slurm_array > /dev/null
done
