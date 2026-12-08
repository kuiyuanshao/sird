#!/bin/bash -e
#SBATCH --job-name=val50_r
#SBATCH --partition=milan
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --array=103-105,115-126,132-135,139-140
#SBATCH --output=logs/r_%A_%a.out
#
# One-time dependency setup on the login node before submitting:
#   module purge && module load R/4.3.2-foss-2023a && Rscript install_r_deps.R
#
# Unified R parallel array (1 task = 1 model x 1 replicate, m = 5):
#   1-80:    nutrition   (1-20 raking [done], 21-40 mice [done], 41-60 rf [done], 61-80 mixgb [done])
#   81-160:  survival_e  (81-100 raking [done], 101-120 mice, 121-140 rf, 141-160 mixgb [done])
#
# Default --array covers the remaining survival_e mice & rf tasks.
# To auto-detect and submit ONLY missing tasks on the VM:
#   IDS=$(for i in $(seq 1 20); do f=$(printf "%04d.RData" "$i"); [ ! -s "survival/simulations/SampleE/Neyman/mice/$f" ] && echo $((100+i)); [ ! -s "survival/simulations/SampleE/Neyman/rf/$f" ] && echo $((120+i)); done | sort -n | paste -sd, -); [ -n "$IDS" ] && sbatch --array="$IDS" run_r_models.sl
# Optional retrieve job after all tasks finish:
#   sbatch --array=0 --time=00:45:00 --mem=12G run_r_models.sl

mkdir -p logs

module purge
module load R/4.3.2-foss-2023a

export R_LIBS_USER="/nesi/nobackup/uoa04264/R_libs_4.3.2:${R_LIBS_USER:+${R_LIBS_USER}:}${HOME}/R/x86_64-pc-linux-gnu-library/4.3"
# Each task forks up to 5 parallel chains across SLURM_CPUS_PER_TASK=5; pin BLAS/OMP to 1 thread per process to avoid 5x5 thread thrashing.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    echo "Running unified retrieval & 5% vs 50% comparison..."
    Rscript run_r_models.R --mode retrieve
else
    echo "Running R array task ${SLURM_ARRAY_TASK_ID} on $(hostname) (${SLURM_CPUS_PER_TASK} CPUs)"
    Rscript run_r_models.R --mode run --task_id "$SLURM_ARRAY_TASK_ID"
fi
