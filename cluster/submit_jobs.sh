#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Submit the 3 final experiments as parallel SLURM jobs.
#
# Usage (from ~/project3):
#   bash cluster/submit_jobs.sh
# ─────────────────────────────────────────────────────────────────────────────

mkdir -p logs results

echo "Submitting 3 experiments in parallel..."
echo ""

JOB1=$(sbatch --parsable cluster/slurm_train.sh FINAL-007)
echo "  FINAL-007  (Best DCGAN — Dropout in D)    →  Job $JOB1"

JOB2=$(sbatch --parsable cluster/slurm_train.sh FINAL-012)
echo "  FINAL-012  (Best cGAN — Spectral Norm)    →  Job $JOB2"

JOB3=$(sbatch --parsable cluster/slurm_train.sh FINAL-014)
echo "  FINAL-014  (cGAN WGAN-GP)                 →  Job $JOB3"

echo ""
echo "Monitor:   squeue -u \$USER"
echo "Logs:      tail -f logs/gan_<jobid>.log"
echo ""
echo "When done: uv run python src/compare_results.py"
