# WPI Turing Cluster — Training Guide

**Login:** `spatadia@turing.wpi.edu` | **Partition:** `academic` | **GPU:** A30 (24 GB) | **CUDA:** 12.6

> All commands below are run from `~/project3` on the cluster unless noted otherwise.

---

## Prerequisites

- WPI account with access to the `academic` partition
- [uv](https://github.com/astral-sh/uv) installed on the cluster (see Step 2)
- WandB API key from [wandb.ai/authorize](https://wandb.ai/authorize)
- PyTorch with CUDA 12.6 (installed via uv, see Step 2)

---

## Step 1 — Copy Files to Cluster

Run from your **local machine**:

```bash
# Initial copy
rsync -avz \
    --exclude='.venv/' --exclude='data/' --exclude='results/' \
    --exclude='outputs/' --exclude='wandb/' --exclude='logs/' \
    "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3/" \
    spatadia@turing.wpi.edu:~/project3/

# After any code change, re-run the same rsync command
```

---

## Step 2 — One-Time Setup on Cluster

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
echo 'source $HOME/.local/bin/env' >> ~/.bashrc

# Install dependencies
cd ~/project3
uv sync
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Make scripts executable
chmod +x cluster/slurm_train.sh cluster/submit_jobs.sh cluster/submit_all_jobs.sh

# Add WandB key
echo 'WANDB_API_KEY=your_key_here' > .env
```

> The login node has no GPU — `torch.cuda.is_available()` returns `False` there. That is expected.

---

## Step 3 — Sanity Check (Optional)

Run one interactive epoch to confirm GPU and WandB work before submitting batch jobs:

```bash
srun --partition=academic --gres=gpu:A30:1 --cpus-per-task=4 --mem=32G --time=00:15:00 --pty bash

# Inside compute node:
cd ~/project3
export PATH="$HOME/.local/bin:$PATH"
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
# → NVIDIA A30

uv run python src/training.py FINAL-007   # Ctrl+C after first epoch
exit
```

---

## Step 4 — Submit Training Jobs

Submit all 3 final experiments in parallel (each gets its own A30 GPU):

```bash
bash cluster/submit_jobs.sh
```

Or submit a single experiment:

```bash
sbatch cluster/slurm_train.sh EXP-015
```

| Experiment   | Description                  | Epochs | ~Runtime |
|--------------|------------------------------|--------|----------|
| `FINAL-007`  | Best DCGAN — Dropout(0.3)    | 100    | ~50 min  |
| `FINAL-012`  | Best cGAN — Spectral Norm    | 100    | ~110 min |
| `FINAL-014`  | cGAN WGAN-GP                 | 100    | ~150 min |

All 3 in parallel → **~3 hours wall-clock** (limited by FINAL-014).

---

## Step 5 — Monitor Jobs

```bash
squeue -u $USER                          # list your jobs
tail -f logs/gan_<jobid>.log             # live log
srun --jobid=<jobid> --pty nvidia-smi    # GPU usage on running job
scancel <jobid>                          # cancel one job
scancel -u $USER                         # cancel all your jobs
```

---

## Step 6 — Compare Results and Promote Best Model

```bash
uv run python src/compare_results.py
```

Then promote the best experiment to the canonical model files:

```bash
# Replace FINAL-012 with whichever experiment wins
cp results/FINAL-012_generator.pt         generator.pt
cp results/FINAL-012_generator_weights.pt generator_weights.pt
cp results/FINAL-012_generate.pt          generate.pt

uv run python src/evaluation.py
# Saves generated_images.png
```

---

## Step 7 — Copy Results Back to Local

Run from your **local machine**:

```bash
rsync -avz \
    spatadia@turing.wpi.edu:~/project3/ \
    "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3/" \
    --exclude='.venv/' --exclude='data/'
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `torch.cuda.is_available()` is False | Expected on login node — only True inside `srun`/`sbatch` |
| `uv: command not found` in job | Add `export PATH="$HOME/.local/bin:$PATH"` — already in `slurm_train.sh` |
| `No module named torch` | Use `uv run python`, not bare `python` |
| `wandb: not logged in` | Check `.env` has `WANDB_API_KEY=...` |
| Job stuck in PD | All A30s busy — check `squeue -u $USER --start` for ETA |
| `generator.pt` missing after job | Job crashed — check `logs/gan_<jobid>.err` |
