# Conditional GAN for MNIST Digit Generation

DS504 Big Data Analytics — Project 3 | WPI Spring 2026 | Shyam Patadia

A Conditional GAN (cGAN) trained on MNIST to generate handwritten digits conditioned
on class labels 0–9. Includes 15 experiments comparing DCGAN and cGAN variants, a
WGAN-GP implementation, and a final cGAN with Spectral Normalization (z_dim=256,
embed_dim=10) that generates all 10 digit classes with intra-class diversity.

---

## Setup

Requires Python 3.12+ and [uv](https://github.com/astral-sh/uv).

```bash
# Install dependencies
uv sync

# Install PyTorch with CUDA 12.6
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# WandB API key (optional — for experiment logging)
echo 'WANDB_API_KEY=your_key_here' > .env
```

---

## Generate Images

```bash
uv run python src/evaluation.py
```

Loads `generate.pt`, generates 25 images (seed 504, labels cycling 0–9), saves
`generated_images.png`. No arguments needed — architecture is inferred from the model.

---

## Train

```bash
# Train the final cGAN model
uv run python src/training.py EXP-015

# Train the best DCGAN (for comparison)
uv run python src/training.py FINAL-007

# List all 15 experiment configs
uv run python -c "from src.configs import EXPERIMENTS; print(list(EXPERIMENTS.keys()))"
```

Saves model files to `results/` and logs to Weights & Biases (`mnist-dcgan` project).

---

## Project Structure

```
project3/
├── src/
│   ├── training.py          # Training loop — all experiments
│   ├── models.py            # Generator, Discriminator, cGAN, WGAN-GP, CGANWrapper
│   ├── configs.py           # Hyperparameter configs for all 15 experiments
│   ├── evaluation.py        # Load model and generate 25-image grid
│   ├── compare_results.py   # Compare experiment results from results/*.json
│   └── create_report_plots.py  # Generate figures for the report
├── cluster/
│   ├── slurm_train.sh       # SLURM job script (WPI Turing cluster)
│   ├── submit_jobs.sh       # Submit 3 final experiments in parallel
│   └── WPI_CLUSTER_GUIDE.md
├── report/
│   ├── report.tex           # ACM-format report
│   └── report_plots/        # Generated figures
├── generate.pt              # Saved model — CGANWrapper (evaluation interface)
├── generator.pt             # Saved model — GeneratorCGAN (full model)
├── generator_weights.pt     # Generator state dict (portable)
└── generated_images.png     # Sample output — 25 digits, seed 504
```

---

## Load the Model

```python
import torch
from src.models import GeneratorCGAN

netG = GeneratorCGAN(z_dim=256, num_classes=10, embed_dim=10)
netG.load_state_dict(torch.load('generator_weights.pt', map_location='cpu', weights_only=True))
netG.eval()

with torch.no_grad():
    z      = torch.randn(25, 256)
    labels = torch.tensor([i % 10 for i in range(25)], dtype=torch.long)
    images = netG(z, labels)        # (25, 1, 28, 28), values in [-1, 1]
    images = (images + 1) / 2       # rescale to [0, 1]
```

---

## Compile the Report

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```
