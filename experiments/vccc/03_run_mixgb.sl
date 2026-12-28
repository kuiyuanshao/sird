#!/bin/bash -e
#SBATCH --job-name=mixgb_vccc
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --array=1-25
#SBATCH --time=06:00:00
#SBATCH --partition=milan

module purge
module load R/4.3.2-foss-2023a

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SAMP="${SAMP:-All}"

echo "Task ID: $SLURM_ARRAY_TASK_ID (20 reps x 7 designs = 140 runs)"
Rscript 03_run_simulation_mixgb.R "$SLURM_ARRAY_TASK_ID" "$SAMP" 25
