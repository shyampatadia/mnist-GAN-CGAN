#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# WPI Turing cluster — SLURM training script
# Usage:
#   sbatch slurm_train.sh EXP-014
#   sbatch slurm_train.sh EXP-015
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=gan_%j
#SBATCH --partition=academic           # only accessible partition for this account
#SBATCH --gres=gpu:A30:1              # A30 is the only GPU type in academic partition
#SBATCH --cpus-per-task=4             # matches num_workers=4 in DataLoader
#SBATCH --mem=32G
#SBATCH --time=05:00:00               # EXP-014 ~3.5h on A30, EXP-015 ~2h
#SBATCH --output=logs/gan_%j.log      # stdout → logs/gan_<jobid>.log
#SBATCH --error=logs/gan_%j.err       # stderr → logs/gan_<jobid>.err

# ── Sanity check ─────────────────────────────────────────────────────────────
if [ -z "$1" ]; then
    echo "ERROR: No experiment ID provided."
    echo "Usage: sbatch slurm_train.sh EXP-014"
    exit 1
fi
EXP_ID=$1

echo "========================================"
echo "Job ID    : $SLURM_JOB_ID"
echo "Node      : $SLURMD_NODENAME"
echo "Experiment: $EXP_ID"
echo "Started   : $(date)"
echo "========================================"

# ── Environment ──────────────────────────────────────────────────────────────
mkdir -p logs

# uv installs to ~/.local/bin on Linux
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Confirm GPU is visible
echo "--- GPU Info ---"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "----------------"

# ── WANDB ─────────────────────────────────────────────────────────────────────
# python-dotenv reads .env automatically — no extra step needed if .env exists.
# If you prefer to hard-code it here instead, uncomment:
# export WANDB_API_KEY="paste_your_key_here"

# ── Run training ──────────────────────────────────────────────────────────────
cd ~/project3
echo "Launching: uv run python src/training.py $EXP_ID"
uv run python src/training.py "$EXP_ID"
EXIT_CODE=$?

echo "========================================"
echo "Finished  : $(date)"
echo "Exit code : $EXIT_CODE"
echo "========================================"
exit $EXIT_CODE
