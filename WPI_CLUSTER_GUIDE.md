# WPI Turing Cluster — GAN Training Guide

**Login:** `spatadia@turing.wpi.edu` | **Partition:** `academic` | **GPU:** `A30` | **CUDA:** `12.6`

> **Important:** The login node has **no GPU**. `torch.cuda.is_available()` returns `False` there — that is expected. All GPU work runs inside `srun` (interactive) or `sbatch` (batch) jobs.

---

## Cluster GPU Reference

| Partition  | GPU Type | Nodes | GPUs/node | Use for          |
|------------|----------|-------|-----------|------------------|
| `academic` | A30      | 9     | 4         | ✅ all jobs here |

---

## Part 1 — Connect

```bash
ssh spatadia@turing.wpi.edu
# Enter WPI password. You are now on the login node.
```

---

## Part 2 — Create Project Directory *(once)*

```bash
mkdir -p ~/project3/logs ~/project3/results
cd ~/project3
pwd
# /home/spatadia/project3
```

---

## Part 3 — Copy Files from Windows *(local machine terminal)*

```bash
cd "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3"

# Source files
scp configs.py models.py training.py evaluation.py compare_results.py pyproject.toml uv.lock slurm_train.sh submit_jobs.sh submit_all_jobs.sh spatadia@turing.wpi.edu:~/project3/

# WANDB key (never commit this to git)
scp .env spatadia@turing.wpi.edu:~/project3/.env
```

**Re-sync after any code change:**
```bash
rsync -avz --exclude='data/' --exclude='outputs/' --exclude='.venv/' --exclude='results/' \
    "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3/" \
    spatadia@turing.wpi.edu:~/project3/
```

---

## Part 4 — Install Environment *(once, on login node)*

```bash
cd ~/project3

# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
echo 'source $HOME/.local/bin/env' >> ~/.bashrc

# Install Python dependencies
uv sync

# Install PyTorch with CUDA 12.6
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Make scripts executable
chmod +x slurm_train.sh submit_jobs.sh submit_all_jobs.sh
```

> Do **not** verify CUDA here — the login node has no GPU. Verify inside an interactive session (Part 5).

---

## Part 5 — WANDB Setup *(once, on login node)*

```bash
cat ~/project3/.env
# Should show: WANDB_API_KEY=<your_key>

# If missing or wrong:
echo 'WANDB_API_KEY=<paste_key_from_wandb.ai/authorize>' > ~/project3/.env

# Test login (no GPU needed):
cd ~/project3
uv run python -c "import wandb; wandb.login()"
# → Successfully logged in to Weights & Biases!
```

---

## Part 6 — Interactive Sanity Check *(recommended before submitting all jobs)*

```bash
# Request a GPU node for 15 minutes
srun --partition=academic --gres=gpu:A30:1 --cpus-per-task=4 \
     --mem=32G --time=00:15:00 --pty bash

# Inside compute node:
cd ~/project3
export PATH="$HOME/.local/bin:$PATH"

# Verify GPU is available (will return True here, unlike login node)
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
# → CUDA: True
# → GPU: NVIDIA A30

# Run 1 epoch — press Ctrl+C after it prints, just confirming it works
uv run python training.py FINAL-007

exit  # back to login node
```

---

## Part 7 — Submit the 3 Final Experiments in Parallel *(final clean run)*

This submits **FINAL-007, FINAL-012, and FINAL-014** simultaneously. Each job gets its own A30 GPU.  
All results are saved per-experiment to `results/` — no file conflicts between parallel jobs.

| Key | Description | Epochs | ~Time |
|-----|-------------|--------|-------|
| `FINAL-007` | Best DCGAN — Dropout(0.3) in D | 100 | ~50 min |
| `FINAL-012` | Best cGAN — Spectral Norm in D | 100 | ~110 min |
| `FINAL-014` | cGAN WGAN-GP (n_critic=5) | 100 | ~150 min |

```bash
cd ~/project3
bash submit_jobs.sh
```

Expected output:
```
Submitting 3 FINAL experiments in parallel...

  FINAL-007 (Best DCGAN — Dropout in D)   →  Job ID: 184720
  FINAL-012 (Best cGAN — Spectral Norm)   →  Job ID: 184721
  FINAL-014 (cGAN WGAN-GP)                →  Job ID: 184722

All 3 jobs queued on academic/A30.
Monitor all:  squeue -u $USER
Cancel all:   scancel -u $USER
```

**Submit a single experiment instead:**
```bash
sbatch slurm_train.sh FINAL-012
```

**Check which A30 nodes are free:**
```bash
sinfo -p academic --format="%N %G %t"
```

---

## Part 8 — Monitor Jobs

```bash
# List all your jobs
squeue -u spatadia

# Estimated start time for pending jobs
squeue -u spatadia --start

# Live log for a specific job
tail -f ~/project3/logs/gan_<jobid>.log

# Watch all logs at once with tmux
tmux new-session -d -s training
tmux split-window -h -t training
tmux send-keys -t training:0.0 "tail -f ~/project3/logs/gan_<jobid1>.log" Enter
tmux send-keys -t training:0.1 "tail -f ~/project3/logs/gan_<jobid2>.log" Enter
tmux attach -t training
# Detach without stopping: Ctrl+B then D

# GPU usage on a running job
srun --jobid=<jobid> --pty nvidia-smi
```

**Cancel jobs:**
```bash
scancel <jobid>               # cancel one specific job
scancel -u spatadia           # cancel ALL your jobs
scancel -u spatadia --state=PENDING   # cancel only queued (not running) jobs
```

---

## Part 9 — Compare Results and Pick the Best Model

Once all jobs finish, run this on the **login node**:

```bash
cd ~/project3
uv run python compare_results.py
```

Output looks like:
```
──────────────────────────────────────────────────────────────────────────────
EXP          model_type      balance     D_x   D_Gz2   G_loss   D_loss  epochs  time(min)
──────────────────────────────────────────────────────────────────────────────
FINAL-012    cgan              1.120   0.554   0.313    1.283    1.148     100      112.5
FINAL-007    dcgan             0.620   0.461   0.439    0.842    1.364     100       51.0
FINAL-014    cgan_wgangp       0.450   0.512   0.488    0.921    2.048     100      152.3
──────────────────────────────────────────────────────────────────────────────

  balance_ratio → ideal = 1.0  (Nash equilibrium)
  D_x           → ideal = 0.5  (D uncertain on real images)
  D_Gz2         → ideal = 0.5  (D uncertain on fake images)

BEST (closest to Nash):  FINAL-012  —  FINAL | EXP-012 | Best cGAN — Spectral Norm
  balance=1.120   D_x=0.554   D_Gz2=0.313   time=112.5 min

To use this model for submission:
  cp results/FINAL-012_generator.pt        generator.pt
  cp results/FINAL-012_generator_weights.pt generator_weights.pt
  cp results/FINAL-012_generate.pt         generate.pt
  python evaluation.py FINAL-012
```

---

## Part 10 — Set Best Model and Run Evaluation

Copy the best experiment's files to the canonical names (run on login node):

```bash
cd ~/project3

# Replace FINAL-012 with whichever experiment compare_results.py recommends
cp results/FINAL-012_generator.pt         generator.pt
cp results/FINAL-012_generator_weights.pt generator_weights.pt
cp results/FINAL-012_generate.pt          generate.pt
```

Run evaluation to generate the 25-image grid:

```bash
uv run python evaluation.py FINAL-012
# Saves generated_images.png
```

---

## Part 11 — Copy Everything Back to Windows *(local machine terminal)*

```bash
cd "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3"

# The three required submission files
scp spatadia@turing.wpi.edu:~/project3/generator.pt .
scp spatadia@turing.wpi.edu:~/project3/generator_weights.pt .
scp spatadia@turing.wpi.edu:~/project3/generate.pt .

# Generated images
scp spatadia@turing.wpi.edu:~/project3/generated_images.png .

# All per-experiment results (summaries, images, models)
scp -r spatadia@turing.wpi.edu:~/project3/results ./results

# Logs
scp -r spatadia@turing.wpi.edu:~/project3/logs ./logs
```

**Or sync everything at once:**
```bash
rsync -avz \
    spatadia@turing.wpi.edu:~/project3/ \
    "D:/DATA_SCIENCE_2025/semester2/big_data_analytics/project3/" \
    --exclude='data/' --exclude='.venv/'
```

---

## Part 12 — Run Evaluation Locally

```bash
python evaluation.py FINAL-012
# Saves generated_images.png
```

---

## Expected Runtimes on A30

| Experiment | Description | Epochs | Time |
|------------|-------------|--------|------|
| `FINAL-007` | Best DCGAN — Dropout(0.3) in D | 100 | ~50 min |
| `FINAL-012` | Best cGAN — Spectral Norm in D | 100 | ~110 min |
| `FINAL-014` | cGAN WGAN-GP (n_critic=5) | 100 | ~150–180 min |

All 3 run in parallel → **total wall-clock ≈ 3 hours** (limited by FINAL-014).  
`slurm_train.sh` time limit is `05:00:00` — covers all experiments.

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `torch.cuda.is_available()` returns False | Running on login node | Only check CUDA inside `srun`/`sbatch` |
| `Invalid partition` | Wrong partition name | Always use `--partition=academic` |
| Job stuck in PD forever | All 36 A30 GPUs busy | `squeue -u spatadia --start` to see ETA |
| `uv: command not found` in SLURM job | Clean environment | Already handled in `slurm_train.sh`; if still failing: `source $HOME/.local/bin/env` |
| `No module named torch` | Wrong python | Use `uv run python`, not `python` |
| `wandb not logged in` | `.env` missing | `echo 'WANDB_API_KEY=your_key' > ~/project3/.env` |
| `generator.pt` missing after job | Python crashed | `cat ~/project3/logs/gan_<jobid>.err` |
| Results overwrite each other | Jobs sharing `generator.pt` | Per-experiment files are in `results/` — `generator.pt` is just the last writer; use `cp` from `results/` to set the right one |
