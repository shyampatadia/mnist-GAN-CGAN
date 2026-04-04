#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Submit the 3 FINAL experiments as independent parallel SLURM jobs.
# Each lands on a separate A30 GPU node simultaneously.
#
# Usage (from ~/project3 on the cluster login node):
#   bash submit_jobs.sh
# ─────────────────────────────────────────────────────────────────────────────

mkdir -p logs results

echo "Submitting 3 FINAL experiments in parallel..."
echo ""

JOB1=$(sbatch --parsable cluster/slurm_train.sh FINAL-007)
echo "  FINAL-007 (Best DCGAN — Dropout in D)          →  Job ID: $JOB1"

JOB2=$(sbatch --parsable cluster/slurm_train.sh FINAL-012)
echo "  FINAL-012 (Best cGAN — Spectral Norm)          →  Job ID: $JOB2"

JOB3=$(sbatch --parsable cluster/slurm_train.sh FINAL-014)
echo "  FINAL-014 (cGAN WGAN-GP)                       →  Job ID: $JOB3"

echo ""
echo "All 3 jobs queued on academic/A30."
echo ""
echo "Monitor all:  squeue -u \$USER"
echo "Cancel all:   scancel -u \$USER"
echo ""
echo "Log files:"
echo "  FINAL-007  →  logs/gan_${JOB1}.log"
echo "  FINAL-012  →  logs/gan_${JOB2}.log"
echo "  FINAL-014  →  logs/gan_${JOB3}.log"
echo ""
echo "After all jobs finish, compare results:"
echo "  uv run python compare_results.py"
