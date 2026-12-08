#!/bin/bash -e
#SBATCH --job-name=val50_py
#SBATCH --partition=milan
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=1-120
#SBATCH --output=logs/py_%A_%a.out
#
# Unified Python parallel array (1 task = 1 model x 1 replicate, m = 5, SIRD 5000 steps; GAIN m = 1):
#   1-60:    nutrition   (1-20 gain, 21-40 sird_bootstrap, 41-60 sird_laplace)
#   61-120:  survival_e  (61-80 gain, 81-100 sird_bootstrap, 101-120 sird_laplace)
#   121-160: optional TabCSDI (121-140 nutrition, 141-160 survival_e)
#
# Note: All 120 core tasks (nutrition + survival_e) already completed at 5000 steps.
# Use OVERWRITE=1 only if you want to overwrite existing parquets:
#   OVERWRITE=1 sbatch --array=21-60,81-120 run_py_models.sl

mkdir -p logs

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

EXTRA_ARGS=()
if [ "${OVERWRITE:-0}" = "1" ]; then
    EXTRA_ARGS+=(--overwrite)
fi

echo "Running Python array task ${SLURM_ARRAY_TASK_ID} on $(hostname) (${SLURM_CPUS_PER_TASK} CPUs, OVERWRITE=${OVERWRITE:-0})"
python run_py_models.py --task_id "$SLURM_ARRAY_TASK_ID" "${EXTRA_ARGS[@]}"
