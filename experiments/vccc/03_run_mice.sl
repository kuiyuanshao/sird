#!/bin/bash -e
#SBATCH --job-name=mice_vccc
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --array=1-500
#SBATCH --time=4:00:00
#SBATCH --partition=milan

module purge
module load R/4.3.2-foss-2023a

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SAMP="${SAMP:-All}"

echo "Task ID: $SLURM_ARRAY_TASK_ID (5 reps x 7 designs = 35 runs)"
Rscript 03_run_simulation_mice.R "$SLURM_ARRAY_TASK_ID" "$SAMP" 500
