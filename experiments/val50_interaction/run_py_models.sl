#!/bin/bash -e
#SBATCH --job-name=val50_py
#SBATCH --partition=milan
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=1-120
#SBATCH --output=logs/py_%A_%a.out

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
