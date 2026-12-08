#!/bin/bash -e
#SBATCH --job-name=tabcsdi_sim
#SBATCH --partition=milan
#SBATCH --cpus-per-task=8
#SBATCH --mem=6G
#SBATCH --time=168:00:00
#SBATCH --array=1-100

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

REP=$SLURM_ARRAY_TASK_ID
TYPES=("SampleE" "SampleOE")
PROFILES=("srs" "balance" "neyman")

for T in "${TYPES[@]}"; do
    for P in "${PROFILES[@]}"; do
        echo "Rep ${REP}, type ${T}, profile ${P} on $(hostname), ${OMP_NUM_THREADS} threads"
        python 03_run_simulation_tabcsdi.py --type "$T" --profile "$P" --start "$REP" --end "$REP"
    done
done
