#!/bin/bash -e
#SBATCH --job-name=sird_bm_nutri
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00
#SBATCH --partition=milan

module purge
module load Python/3.11.3-gimkl-2022a

export PYTHONNOUSERSITE=1
source "${VIRTUAL_ENV_PATH:-/nesi/nobackup/uoa04264/sird-laplace-venv}/bin/activate"

python run_bm_nutri.py --profile all --n_rep 20
