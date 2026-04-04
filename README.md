# Project 3 — Conditional GAN (cGAN) for MNIST Digit Generation

**Course:** Big Data Analytics | WPI Spring 2026  
**Author:** Shyam Patadia (spatadia@wpi.edu)

---

## Overview

A **Conditional GAN (cGAN)** trained on MNIST (60,000 training images) to generate
handwritten digit images conditioned on class labels 0–9.

Unlike a standard DCGAN which generates random digits with no class control, the cGAN
conditions both the Generator and Discriminator on a class label. This allows you to
request a specific digit — ask for a "3" and get a "3".

**Final model:** EXP-015 — cGAN with Spectral Normalization, z_dim=256, embed_dim=10.
Selected after 15 experiments comparing DCGAN and cGAN variants. Produces bold,
diverse, recognizable digits across all 10 classes.

---

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- NVIDIA GPU with CUDA 12.6 recommended (CPU works but is slow)

---

## Setup

```bash
# Install dependencies
uv sync

# Install PyTorch with CUDA support
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Configure Weights & Biases (optional — for logging)
echo 'WANDB_API_KEY=your_key_here' > .env
```

---

## Generating Images from the Saved Model

```bash
python evaluation.py
```

Loads `generate.pt` automatically, generates 25 images (seed 504) cycling through
all 10 digit classes, and saves the result as `generated_images.png`.

No arguments needed — z_dim and architecture are inferred directly from the saved model.

---

## Loading the Model Manually

```python
import torch
from models import GeneratorCGAN

# Load via state dict (most portable)
netG = GeneratorCGAN(z_dim=256, num_classes=10, embed_dim=10)
netG.load_state_dict(torch.load('generator_weights.pt', map_location='cpu',
                                 weights_only=True))
netG.eval()

# Generate a batch of digit 3
with torch.no_grad():
    z      = torch.randn(25, 256)
    labels = torch.full((25,), 3, dtype=torch.long)   # all digit-3
    images = netG(z, labels)   # shape: (25, 1, 28, 28), values in [-1, 1]

# Generate a batch of digit 7
with torch.no_grad():
    z      = torch.randn(25, 256)
    labels = torch.full((25,), 7, dtype=torch.long)
    images = netG(z, labels)

# Generate one of each digit (0–9 cycling across 25 slots)
with torch.no_grad():
    z      = torch.randn(25, 256)
    labels = torch.tensor([i % 10 for i in range(25)], dtype=torch.long)
    images = netG(z, labels)

# Rescale from [-1, 1] to [0, 1] for display
images = (images + 1) / 2
```

---

## Training from Scratch

```bash
# Train the final cGAN model (EXP-015)
python training.py EXP-015

# Train the best DCGAN model (EXP-007, for comparison)
python training.py FINAL-007

# List all available experiments
python -c "from configs import EXPERIMENTS; print(list(EXPERIMENTS.keys()))"
```

Training details for EXP-015:
- Downloads MNIST automatically into `./data/` on first run
- Logs metrics and image grids to Weights & Biases (`mnist-dcgan` project)
- Saves `results/EXP-015_generator.pt` and `results/EXP-015_generator_weights.pt`
- Saves a 5×5 image grid every 10 epochs to `outputs/`
- Runtime: ~65 min on NVIDIA A30

After training, promote to submission files:
```bash
cp results/EXP-015_generator.pt         generator.pt
cp results/EXP-015_generator_weights.pt generator_weights.pt
cp results/EXP-015_generate.pt          generate.pt
python evaluation.py EXP-015
```

---

## Architecture

### Generator — GeneratorCGAN

Takes a noise vector `z` and class label `y`, combines them via label embedding,
upsamples through two bilinear+conv blocks to produce a 28×28 grayscale image.

| Layer | Output Shape | Notes |
|---|---|---|
| Embedding(10, 10) on label | (B, 10) | Learns per-class representation |
| concat(z, emb) | (B, 266) | z=256, emb=10 |
| Linear + BatchNorm1d + ReLU | (B, 12544) | |
| Reshape | (B, 256, 7, 7) | |
| Upsample(×2) + Conv2d(256→128) + BN + ReLU | (B, 128, 14, 14) | |
| Upsample(×2) + Conv2d(128→64) + BN + ReLU | (B, 64, 28, 28) | |
| Conv2d(64→1) + Tanh | (B, 1, 28, 28) | Output in [-1, 1] |

Upsample + Conv2d is used instead of ConvTranspose2d to eliminate checkerboard
artifacts (Odena et al. 2016).

### Discriminator — DiscriminatorCGAN with Spectral Normalization

Takes an image and class label, combines them as a 2-channel input, and predicts
whether the (image, label) pair is real or fake.

| Layer | Output Shape | Notes |
|---|---|---|
| Embedding(10, 10) + Linear(10→784) | (B, 1, 28, 28) | Projected label map |
| concat(image, label_map) | (B, 2, 28, 28) | |
| SN(Conv2d(2→64, k=4, s=2)) + LeakyReLU(0.2) | (B, 64, 14, 14) | |
| SN(Conv2d(64→128, k=4, s=2)) + BN + LeakyReLU | (B, 128, 7, 7) | |
| SN(Conv2d(128→256, k=3, s=1)) + BN + LeakyReLU | (B, 256, 7, 7) | |
| Flatten + SN(Linear(12544→1)) | (B, 1) | Raw logit, no sigmoid |

SN = `nn.utils.spectral_norm` (Miyato et al. ICLR 2018). Constrains the Lipschitz
constant of each layer, preventing D from overpowering G during training.

Loss: `BCEWithLogitsLoss` (sigmoid applied internally).

---

## Hyperparameters (EXP-015 — Final Model)

| Parameter | Value | Reason |
|---|---|---|
| z_dim | 256 | Large noise space → diverse samples per class |
| embed_dim | 10 | Small embedding → z dominates, prevents mode collapse |
| Batch size | 256 | Speed + stability |
| Epochs | 100 | Optimal stopping (200 epochs showed late-run drift) |
| lr_G | 0.0002 | Standard DCGAN |
| lr_D | 0.0001 | Asymmetric — slows D to maintain balance |
| G steps per D step | 2 | G gets 2× gradient updates per D step |
| Label smoothing | 0.9 | Real labels = 0.9, prevents D overconfidence |
| Spectral norm | True | Lipschitz constraint on D |
| Mixed precision (AMP) | True | FP16 forward, FP32 accumulation — faster |
| Optimizer | Adam, betas=(0.5, 0.999) | Standard GAN setup |

---

## Experiment Summary

15 experiments were run across two GAN families:

| EXP | Type | balance | D_x | D_Gz2 | Visual |
|---|---|---|---|---|---|
| 001 | DCGAN baseline | 8.25 | 0.87 | 0.10 | OK |
| 005 | +G_steps+smooth+asymLR | 1.47 | 0.61 | 0.29 | Good |
| 007 | +Dropout(D) | **0.62** | 0.46 | 0.44 | Best DCGAN |
| 011 | cGAN baseline | 0.87 | 0.52 | 0.37 | All 10 digits |
| 012 | +SpectralNorm | 1.05 | 0.55 | 0.34 | Mode collapse |
| 014 | WGAN-GP | ~0.45 | ~0.51 | ~0.49 | Wasserstein |
| **015** | **z=256, emb=10** | **0.89** | **0.53** | **0.38** | **Best visual** |

`balance = G_loss / D_loss`, ideal = 1.0 (Nash equilibrium).
`D_x` and `D_Gz2`, ideal = 0.5 (D maximally uncertain).

Full experiment details, architecture notes, and reproduction steps in
`FINAL_STEPS_REPRO.txt`.

---

## GAN Variation — Why cGAN

The assignment bonus requires a variation of the basic GAN model (e.g., cGAN, CycleGAN).

This project implements **cGAN** (Mirza & Osindero, 2014):
- Standard GAN generates random digits with no class control and suffers from
  class imbalance (EXP-010 produced no 0s or 8s across 25 samples)
- cGAN conditions both G and D on the class label, making all 10 digits structurally
  guaranteed and allowing explicit digit selection at inference time
- EXP-014 additionally implements **WGAN-GP** (Gulrajani et al. 2017) — a second
  GAN variation using Wasserstein loss and gradient penalty instead of BCE

---

## Deliverables

| File | Description |
|---|---|
| `training.py` | Training script — all 15 experiments via `python training.py <EXP-KEY>` |
| `models.py` | All model architectures (Generator, Discriminator, Critic, CGANWrapper) |
| `configs.py` | Hyperparameter configs for all 15 experiments |
| `evaluation.py` | Load model and generate 25-image grid |
| `generator.pt` | Full saved model (EXP-015 cGAN) |
| `generator_weights.pt` | Generator state dict (EXP-015 cGAN) |
| `generate.pt` | CGANWrapper — single-argument interface for evaluation.py |
| `generated_images.png` | 25 generated digits, seed 504, classes 0–9 cycling |
