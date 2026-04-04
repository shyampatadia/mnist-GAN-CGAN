#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# WPI Turing cluster — SLURM job script
#
# Usage (from ~/project3):
#   sbatch cluster/slurm_train.sh EXP-015
#   sbatch cluster/slurm_train.sh FINAL-007
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=gan_%j
#SBATCH --partition=academic
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/gan_%j.log
#SBATCH --error=logs/gan_%j.err

if [ -z "$1" ]; then
    echo "ERROR: No experiment ID provided."
    echo "Usage: sbatch cluster/slurm_train.sh EXP-015"
    exit 1
fi
EXP_ID=$1

echo "========================================"
echo "Job ID    : $SLURM_JOB_ID"
echo "Node      : $SLURMD_NODENAME"
echo "Experiment: $EXP_ID"
echo "Started   : $(date)"
echo "========================================"

mkdir -p logs results

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "--- GPU ---"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "-----------"

cd ~/project3
echo "Launching: uv run python src/training.py $EXP_ID"
uv run python src/training.py "$EXP_ID"
EXIT_CODE=$?

echo "========================================"
echo "Finished  : $(date)"
echo "Exit code : $EXIT_CODE"
echo "========================================"
exit $EXIT_CODE
