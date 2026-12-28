#!/bin/bash -e
#SBATCH --job-name=tabcsdi_vccc
#SBATCH --partition=milan
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=60:00:00
#SBATCH --array=1-100

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

REP=$SLURM_ARRAY_TASK_ID
DESIGNS=("srs" "rs" "wrs" "sfs" "ods_tail" "neyman_ods" "neyman_inf")

for D in "${DESIGNS[@]}"; do
    echo "Rep ${REP}, design ${D} on $(hostname), ${OMP_NUM_THREADS} threads"
    python 03_run_simulation_tabcsdi.py --profile "$D" --start "$REP" --end "$REP"
done
