#!/bin/bash -e
#SBATCH --job-name=mice_surv
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=1-100
#SBATCH --time=96:00:00
#SBATCH --partition=milan

module purge
module load R/4.3.2-foss-2023a

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export SAMP="${SAMP:-All}"
HALF_TASKS=50

if [ "$SLURM_ARRAY_TASK_ID" -le "$HALF_TASKS" ]; then
    TYPE="SampleE"
    CHUNK_ID=$SLURM_ARRAY_TASK_ID
else
    TYPE="SampleOE"
    CHUNK_ID=$((SLURM_ARRAY_TASK_ID - HALF_TASKS))
fi

echo "Task ID: $SLURM_ARRAY_TASK_ID | Type: $TYPE | Chunk: $CHUNK_ID/$HALF_TASKS"
Rscript 03_run_simulation_mice.R "$CHUNK_ID" "$TYPE" "$SAMP" "$HALF_TASKS"
