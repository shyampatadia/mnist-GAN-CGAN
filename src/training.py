import os
import sys
import time
import json
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend — must be set before importing pyplot
import matplotlib.pyplot as plt
from dotenv import load_dotenv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import wandb

from configs import EXPERIMENTS
from models import (Generator, Discriminator, GeneratorCGAN,
                    DiscriminatorCGAN, DiscriminatorACGAN, CriticCGAN,
                    CGANWrapper, weights_init)

# ── Load API key from .env ────────────────────────────────────────────────────
load_dotenv()

# If no WandB API key is found, disable WandB entirely so all wandb.* calls
# become silent no-ops and training runs without prompting for login.
if not os.environ.get('WANDB_API_KEY'):
    os.environ['WANDB_MODE'] = 'disabled'
    print("WandB disabled — no WANDB_API_KEY found. Training will run without logging.")

# ── Device ───────────────────────────────────────────────────────────────────
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# cuDNN auto-tuner — picks fastest conv algorithm for fixed input sizes
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT CONFIG — loaded from configs.py
# Usage:  python training.py            → runs default (EXP-011)
#         python training.py EXP-001   → reproduces experiment 1
#         python training.py EXP-007   → reproduces experiment 7
# ══════════════════════════════════════════════════════════════════════════════
_key = sys.argv[1] if len(sys.argv) > 1 else "EXP-011"
if _key not in EXPERIMENTS:
    raise ValueError(f"Unknown experiment '{_key}'. Available: {list(EXPERIMENTS.keys())}")
cfg = EXPERIMENTS[_key]
print(f"Running: {cfg.experiment_id}")

EXPERIMENT_ID   = cfg.experiment_id
EXPERIMENT_NOTE = cfg.experiment_note
Z_DIM           = cfg.z_dim
BATCH_SIZE      = cfg.batch_size
NUM_EPOCHS      = cfg.num_epochs
LR_G            = cfg.lr_g
LR_D            = cfg.lr_d
BETAS           = cfg.betas
IMAGE_SIZE      = cfg.image_size
G_STEPS         = cfg.g_steps
LABEL_SMOOTH    = cfg.label_smooth
use_amp         = cfg.use_amp and torch.cuda.is_available()
# ══════════════════════════════════════════════════════════════════════════════

# ── Data ─────────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # scale pixels to [-1, 1] to match tanh output
])

if cfg.dataset == "fashion_mnist":
    trainset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
else:
    trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# num_workers=0 on Windows (multiprocessing spawn issues); use 4 on Linux/GPU cluster
_num_workers = 0 if platform.system() == 'Windows' else 4
_pin_memory  = torch.cuda.is_available()   # page-locked memory → faster H→D transfer

dataloader = DataLoader(
    trainset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=_num_workers, pin_memory=_pin_memory,
    persistent_workers=(_num_workers > 0),  # keep workers alive between epochs
    drop_last=True,
)


# Model classes and weights_init imported from models.py
# (Defined there so torch.save/load resolves them as 'models.ClassName'
#  instead of '__main__.ClassName', keeping evaluation.py compatible.)


# ── Build models ─────────────────────────────────────────────────────────────
if cfg.model_type == "cgan_wgangp":
    netG = GeneratorCGAN(
        z_dim=Z_DIM, num_classes=cfg.num_classes, embed_dim=cfg.embed_dim,
    ).to(device)
    netD = CriticCGAN(
        num_classes=cfg.num_classes, embed_dim=cfg.embed_dim,
    ).to(device)
elif cfg.model_type == "cgan_acgan":
    netG = GeneratorCGAN(
        z_dim=Z_DIM, num_classes=cfg.num_classes, embed_dim=cfg.embed_dim,
    ).to(device)
    netD = DiscriminatorACGAN(
        num_classes=cfg.num_classes, spectral_norm=cfg.spectral_norm_d,
        dropout=cfg.dropout_d,
    ).to(device)
elif cfg.model_type == "cgan":
    netG = GeneratorCGAN(
        z_dim=Z_DIM, num_classes=cfg.num_classes, embed_dim=cfg.embed_dim,
    ).to(device)
    netD = DiscriminatorCGAN(
        num_classes=cfg.num_classes, embed_dim=cfg.embed_dim, dropout=cfg.dropout_d,
        spectral_norm=cfg.spectral_norm_d,
    ).to(device)
else:
    netG = Generator(z_dim=Z_DIM, use_upsample=cfg.use_upsample_g).to(device)
    netD = Discriminator(dropout=cfg.dropout_d).to(device)
netG.apply(weights_init)
netD.apply(weights_init)

# ── Optimizers & Loss ─────────────────────────────────────────────────────────
optimizerG = torch.optim.Adam(netG.parameters(), lr=LR_G, betas=BETAS)
optimizerD = torch.optim.Adam(netD.parameters(), lr=LR_D, betas=BETAS)
criterion     = nn.BCEWithLogitsLoss()
criterion_cls = nn.CrossEntropyLoss()  # auxiliary classifier loss (cgan_acgan only)

# Mixed precision scalers — handle gradient scaling for FP16
scaler_G = torch.amp.GradScaler('cuda', enabled=use_amp)
scaler_D = torch.amp.GradScaler('cuda', enabled=use_amp)

# LR schedulers — only created when cfg.use_schedulers is True
if cfg.use_schedulers:
    schedulerG = torch.optim.lr_scheduler.StepLR(optimizerG, step_size=cfg.lr_step, gamma=cfg.lr_gamma)
    schedulerD = torch.optim.lr_scheduler.StepLR(optimizerD, step_size=cfg.lr_step, gamma=cfg.lr_gamma)

# Fixed noise — same across all experiments for fair visual comparison
fixed_noise = torch.randn(25, Z_DIM, device=device)
# cGAN: fixed labels cycling through [0..9, 0..9, 0..4] so every digit appears
fixed_labels = (
    torch.tensor([i % cfg.num_classes for i in range(25)], device=device)
    if cfg.model_type in ("cgan", "cgan_acgan", "cgan_wgangp") else None
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _make_wandb_image_grid(images_tensor):
    """Save epoch grid to outputs/ and return wandb.Image from the file path.
    Avoids passing numpy arrays to wandb.Image directly, which creates temp
    files in Windows TEMP that can be deleted by cleanup processes mid-training.
    """
    n = 5
    h = w = IMAGE_SIZE
    imgs = images_tensor.numpy()
    I_generated = np.empty((h * n, w * n))
    for i in range(n):
        for j in range(n):
            img = imgs[i * n + j, 0]
            img = (img + 1) / 2
            I_generated[i*h:(i+1)*h, j*w:(j+1)*w] = img
    os.makedirs('outputs', exist_ok=True)
    path = 'outputs/_wandb_grid_tmp.png'
    plt.figure(figsize=(4, 4))
    plt.axis("off")
    plt.imshow(I_generated, cmap='gray')
    plt.savefig(path, bbox_inches='tight', dpi=72)
    plt.close()
    return wandb.Image(path, caption="5x5 generated digits (fixed noise)")


def _gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated(device) / 1024 ** 2
    return None


def _save_grid(images_tensor, epoch):
    """Save a 5x5 grid of generated images to outputs/."""
    n = 5
    h = w = IMAGE_SIZE
    imgs = images_tensor.numpy()
    I_generated = np.empty((h * n, w * n))
    for i in range(n):
        for j in range(n):
            img = imgs[i * n + j, 0]
            img = (img + 1) / 2
            I_generated[i*h:(i+1)*h, j*w:(j+1)*w] = img
    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(4, 4))
    plt.axis("off")
    plt.imshow(I_generated, cmap='gray')
    plt.savefig(f'outputs/epoch_{epoch:03d}.png', bbox_inches='tight')
    plt.close()


def plot_losses(G_losses, D_losses):
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="Generator")
    plt.plot(D_losses, label="Discriminator")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/loss_plot.png')
    plt.close()


# ── WGAN-GP gradient penalty ──────────────────────────────────────────────────
def compute_gradient_penalty(critic, real, fake, real_labels, fake_labels):
    """Interpolate between real and fake, compute gradient w.r.t. interpolated samples."""
    B   = real.size(0)
    eps = torch.rand(B, 1, 1, 1, device=real.device)
    interp = (eps * real + (1 - eps) * fake).requires_grad_(True)
    d_interp = critic(interp, real_labels)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    grads   = grads.view(B, -1)
    penalty = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return penalty


# ── Training ─────────────────────────────────────────────────────────────────
def train():
    run = wandb.init(
        project="mnist-dcgan",
        name=f"{EXPERIMENT_ID}",
        notes=EXPERIMENT_NOTE,
        config={
            "experiment_id":  EXPERIMENT_ID,
            "architecture":   cfg.model_type.upper(),
            "dataset":        cfg.dataset.upper(),
            "z_dim":          Z_DIM,
            "batch_size":     BATCH_SIZE,
            "num_epochs":     NUM_EPOCHS,
            "lr_G":           LR_G,
            "lr_D":           LR_D,
            "beta1":          BETAS[0],
            "beta2":          BETAS[1],
            "g_steps":        G_STEPS,
            "label_smooth":   LABEL_SMOOTH,
            "dropout_d":      cfg.dropout_d,
            "use_upsample_g": cfg.use_upsample_g,
            "use_schedulers": cfg.use_schedulers,
            "mixed_precision": use_amp,
            "model_type":     cfg.model_type,
            "spectral_norm_d": cfg.spectral_norm_d,
            "aux_lambda":     cfg.aux_lambda,
            "use_wgan":       cfg.use_wgan,
            "lambda_gp":      cfg.lambda_gp,
            "n_critic":       cfg.n_critic,
            "loss_fn":        "Wasserstein" if cfg.use_wgan else "BCEWithLogitsLoss",
            "optimizer":      "Adam",
            "image_size":     IMAGE_SIZE,
            "num_train_imgs": len(trainset),
            "device":         str(device),
            "g_params":       sum(p.numel() for p in netG.parameters()),
            "d_params":       sum(p.numel() for p in netD.parameters()),
        },
    )

    # Log gradients + weights histograms every 100 batches
    wandb.watch(netG, criterion, log="all", log_freq=100)
    wandb.watch(netD, criterion, log="all", log_freq=100)

    G_losses, D_losses = [], []
    global_step  = 0
    training_start = time.time()

    # Track bests and final epoch metrics for summary JSON
    best_G_loss = float('inf')
    best_D_loss = float('inf')
    best_G_epoch = best_D_epoch = 1
    final_dx = final_dgz2 = 0.0

    for epoch in range(NUM_EPOCHS):
        g_loss_epoch = d_loss_epoch = 0.0
        dx_epoch = dgz1_epoch = dgz2_epoch = 0.0
        epoch_start = time.time()

        for real_images, real_class_labels in dataloader:
            real_images       = real_images.to(device)
            real_class_labels = real_class_labels.to(device)
            b_size = real_images.size(0)

            real_labels = torch.full((b_size, 1), LABEL_SMOOTH, device=device)
            fake_labels = torch.zeros(b_size, 1, device=device)

            if cfg.model_type == "cgan_wgangp":
                # ── WGAN-GP: train critic n_critic times, then G once ────
                fake_class_labels = torch.randint(
                    0, cfg.num_classes, (b_size,), device=device
                )
                for _ in range(cfg.n_critic):
                    netD.zero_grad()
                    noise       = torch.randn(b_size, Z_DIM, device=device)
                    fake_images = netG(noise, fake_class_labels).detach()
                    out_real    = netD(real_images, real_class_labels)
                    out_fake1   = netD(fake_images, fake_class_labels)
                    gp          = compute_gradient_penalty(
                        netD, real_images, fake_images,
                        real_class_labels, fake_class_labels,
                    )
                    loss_real   = out_real.mean()
                    loss_fake   = out_fake1.mean()
                    # Wasserstein D loss: maximise E[D(real)] - E[D(fake)]
                    loss_D      = loss_fake - loss_real + cfg.lambda_gp * gp
                    loss_D.backward()
                    optimizerD.step()

                # G step (once per n_critic D steps)
                netG.zero_grad()
                noise_g          = torch.randn(b_size, Z_DIM, device=device)
                gen_class_labels = torch.randint(0, cfg.num_classes, (b_size,), device=device)
                fake_images      = netG(noise_g, gen_class_labels)
                out_fake2        = netD(fake_images, gen_class_labels)
                loss_G           = -out_fake2.mean()
                loss_G.backward()
                optimizerG.step()

            else:
                # ── BCE path (dcgan / cgan / cgan_acgan) ─────────────────
                # ── Train Discriminator ──────────────────────────────────────
                netD.zero_grad()
                with torch.amp.autocast('cuda', enabled=use_amp):
                    if cfg.model_type == "cgan":
                        out_real    = netD(real_images, real_class_labels)
                        fake_class_labels = torch.randint(
                            0, cfg.num_classes, (b_size,), device=device
                        )
                        noise       = torch.randn(b_size, Z_DIM, device=device)
                        fake_images = netG(noise, fake_class_labels)
                        out_fake1   = netD(fake_images.detach(), fake_class_labels)
                        loss_real   = criterion(out_real, real_labels)
                        loss_fake   = criterion(out_fake1, fake_labels)
                        loss_D      = loss_real + loss_fake
                    elif cfg.model_type == "cgan_acgan":
                        _adv_real, _cls_real = netD(real_images)
                        fake_class_labels = torch.randint(
                            0, cfg.num_classes, (b_size,), device=device
                        )
                        noise       = torch.randn(b_size, Z_DIM, device=device)
                        fake_images = netG(noise, fake_class_labels)
                        _adv_fake1, _cls_fake1 = netD(fake_images.detach())
                        loss_real   = criterion(_adv_real,  real_labels)
                        loss_fake   = criterion(_adv_fake1, fake_labels)
                        loss_cls_d  = (criterion_cls(_cls_real,  real_class_labels) +
                                       criterion_cls(_cls_fake1, fake_class_labels))
                        loss_D      = loss_real + loss_fake + cfg.aux_lambda * loss_cls_d
                        out_real, out_fake1 = _adv_real, _adv_fake1  # for metrics
                    else:
                        out_real    = netD(real_images)
                        noise       = torch.randn(b_size, Z_DIM, device=device)
                        fake_images = netG(noise)
                        out_fake1   = netD(fake_images.detach())
                        loss_real   = criterion(out_real, real_labels)
                        loss_fake   = criterion(out_fake1, fake_labels)
                        loss_D      = loss_real + loss_fake
                scaler_D.scale(loss_D).backward()
                scaler_D.step(optimizerD)
                scaler_D.update()

                # ── Train Generator (G_STEPS times per D step) ───────────────
                for _ in range(G_STEPS):
                    netG.zero_grad()
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        noise_g = torch.randn(b_size, Z_DIM, device=device)
                        if cfg.model_type == "cgan":
                            gen_class_labels = torch.randint(
                                0, cfg.num_classes, (b_size,), device=device
                            )
                            fake_images = netG(noise_g, gen_class_labels)
                            out_fake2   = netD(fake_images, gen_class_labels)
                            loss_G      = criterion(out_fake2, torch.ones(b_size, 1, device=device))
                        elif cfg.model_type == "cgan_acgan":
                            gen_class_labels   = torch.randint(
                                0, cfg.num_classes, (b_size,), device=device
                            )
                            fake_images        = netG(noise_g, gen_class_labels)
                            _adv_fake2, _cls_fake2 = netD(fake_images)
                            loss_G  = (criterion(_adv_fake2, torch.ones(b_size, 1, device=device)) +
                                       cfg.aux_lambda * criterion_cls(_cls_fake2, gen_class_labels))
                            out_fake2 = _adv_fake2  # for metrics
                        else:
                            fake_images = netG(noise_g)
                            out_fake2   = netD(fake_images)
                            loss_G      = criterion(out_fake2, torch.ones(b_size, 1, device=device))
                    scaler_G.scale(loss_G).backward()
                    scaler_G.step(optimizerG)
                    scaler_G.update()

            # ── Batch metrics ────────────────────────────────────────────
            # BCE path: apply sigmoid for interpretable 0-1 probabilities
            # WGAN-GP path: raw Wasserstein scores (not in [0,1] — that's expected)
            if cfg.model_type == "cgan_wgangp":
                D_x   = out_real.mean().item()
                D_Gz1 = out_fake1.mean().item()
                D_Gz2 = out_fake2.mean().item()
            else:
                D_x   = torch.sigmoid(out_real).mean().item()
                D_Gz1 = torch.sigmoid(out_fake1).mean().item()
                D_Gz2 = torch.sigmoid(out_fake2).mean().item()

            batch_log = {
                "batch/loss_D":      loss_D.item(),
                "batch/loss_D_real": loss_real.item(),
                "batch/loss_D_fake": loss_fake.item(),
                "batch/loss_G":      loss_G.item(),
                "batch/D_x":         D_x,
                "batch/D_G_z1":      D_Gz1,
                "batch/D_G_z2":      D_Gz2,
            }
            mem = _gpu_memory_mb()
            if mem is not None:
                batch_log["batch/gpu_memory_mb"] = mem

            wandb.log(batch_log, step=global_step)
            global_step += 1

            g_loss_epoch += loss_G.item()
            d_loss_epoch += loss_D.item()
            dx_epoch     += D_x
            dgz1_epoch   += D_Gz1
            dgz2_epoch   += D_Gz2

        # ── Per-epoch aggregation ────────────────────────────────────────
        n_batches      = len(dataloader)
        g_loss_epoch  /= n_batches
        d_loss_epoch  /= n_batches
        dx_epoch      /= n_batches
        dgz1_epoch    /= n_batches
        dgz2_epoch    /= n_batches
        epoch_time     = time.time() - epoch_start

        G_losses.append(g_loss_epoch)
        D_losses.append(d_loss_epoch)

        # Derived balance metrics
        balance_ratio  = g_loss_epoch / (d_loss_epoch + 1e-8)  # >1 = D winning
        d_dominance    = dx_epoch - dgz2_epoch                 # 0 = balanced

        if g_loss_epoch < best_G_loss:
            best_G_loss, best_G_epoch = g_loss_epoch, epoch + 1
        if d_loss_epoch < best_D_loss:
            best_D_loss, best_D_epoch = d_loss_epoch, epoch + 1

        print(f"Epoch [{epoch+1:>3}/{NUM_EPOCHS}]  "
              f"D_loss: {d_loss_epoch:.4f}  G_loss: {g_loss_epoch:.4f}  "
              f"D(x): {dx_epoch:.4f}  D(G(z)): {dgz1_epoch:.4f}/{dgz2_epoch:.4f}  "
              f"balance: {balance_ratio:.2f}  time: {epoch_time:.1f}s")

        # ── Fixed-noise sample ───────────────────────────────────────────
        netG.eval()
        with torch.no_grad():
            if cfg.model_type in ("cgan", "cgan_acgan", "cgan_wgangp"):
                sample = netG(fixed_noise, fixed_labels).detach().cpu()
            else:
                sample = netG(fixed_noise).detach().cpu()
        netG.train()

        epoch_log = {
            # Losses
            "epoch/loss_G":            g_loss_epoch,
            "epoch/loss_D":            d_loss_epoch,
            # Discriminator outputs
            "epoch/D_x_mean":          dx_epoch,
            "epoch/D_G_z1_mean":       dgz1_epoch,
            "epoch/D_G_z2_mean":       dgz2_epoch,
            # Balance indicators (key for experiment comparison)
            "epoch/balance_ratio":     balance_ratio,   # ideal ≈ 1.0
            "epoch/D_dominance":       d_dominance,     # ideal ≈ 0.0
            # Timing
            "epoch/epoch_time_s":      epoch_time,
            "epoch/total_time_min":    (time.time() - training_start) / 60,
            # Visual progress
            "epoch/generated_images":  _make_wandb_image_grid(sample),
            "epoch/num":               epoch + 1,
        }
        if torch.cuda.is_available():
            epoch_log["epoch/gpu_memory_peak_mb"] = (
                torch.cuda.max_memory_allocated(device) / 1024 ** 2
            )
            torch.cuda.reset_peak_memory_stats(device)

        wandb.log(epoch_log, step=global_step)

        # Step LR schedulers if enabled
        if cfg.use_schedulers:
            schedulerG.step()
            schedulerD.step()
            wandb.log({
                "epoch/lr_G": schedulerG.get_last_lr()[0],
                "epoch/lr_D": schedulerD.get_last_lr()[0],
            }, step=global_step)

        # Track final epoch metrics for summary JSON
        final_dx   = dx_epoch
        final_dgz2 = dgz2_epoch

        # Local disk save every 10 epochs
        if (epoch + 1) % 10 == 0:
            _save_grid(sample, epoch + 1)

    total_time_min = (time.time() - training_start) / 60
    return G_losses, D_losses, run, best_G_loss, best_G_epoch, best_D_loss, best_D_epoch, total_time_min, final_dx, final_dgz2


# ── Final image generation (matches instruction's plotting code) ──────────────
def generate_final_images():
    np.random.seed(504)
    h = w = IMAGE_SIZE
    num_gen = 25

    netG.eval()
    with torch.no_grad():
        z = torch.zeros(num_gen, Z_DIM, device=device).normal_().clamp_(-0.8, 0.8)
        if cfg.model_type in ("cgan", "cgan_acgan", "cgan_wgangp"):
            # Explicitly generate all 10 digits/classes (cycles 0-9 across 25 slots)
            lbls = torch.tensor(
                [i % cfg.num_classes for i in range(num_gen)], device=device
            )
            generated_images = netG(z, lbls).detach().cpu().numpy()
        else:
            generated_images = netG(z).detach().cpu().numpy()
    generated_images = (generated_images + 1) / 2

    n = np.sqrt(num_gen).astype(np.int32)
    I_generated = np.empty((h * n, w * n))
    for i in range(n):
        for j in range(n):
            I_generated[i*h:(i+1)*h, j*w:(j+1)*w] = generated_images[i*n+j, 0].reshape(28, 28)

    os.makedirs('outputs', exist_ok=True)
    plt.figure(figsize=(4, 4))
    plt.axis("off")
    plt.imshow(I_generated, cmap='gray')
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/{_key}_final_25_images.png', bbox_inches='tight')
    plt.savefig('outputs/final_25_images.png', bbox_inches='tight')  # canonical copy
    plt.close()

    return I_generated


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    G_losses, D_losses, run, best_G, best_G_ep, best_D, best_D_ep, total_min, final_dx, final_dgz2 = train()
    plot_losses(G_losses, D_losses)

    # Remove wandb hooks before saving so the model can be pickled cleanly
    wandb.unwatch(netG)
    wandb.unwatch(netD)

    # ── Per-experiment results directory (safe for parallel runs) ─────────────
    os.makedirs('results', exist_ok=True)

    _eval_g = CGANWrapper(netG, num_classes=cfg.num_classes) if cfg.model_type in ("cgan", "cgan_acgan", "cgan_wgangp") else netG

    # Experiment-specific files — no filename conflicts when all experiments run in parallel
    torch.save(netG,             f'results/{_key}_generator.pt')
    torch.save(netG.state_dict(),f'results/{_key}_generator_weights.pt')
    torch.save(_eval_g,          f'results/{_key}_generate.pt')

    # Canonical names — evaluation.py looks for these; overwritten by the last job to finish
    # (select the best experiment manually with: copy_best.sh EXP-012)
    torch.save(netG,             './generator.pt')
    torch.save(netG.state_dict(),'./generator_weights.pt')
    torch.save(_eval_g,          './generate.pt')

    # ── Summary JSON — read by compare_results.py ─────────────────────────────
    summary = {
        "experiment_id":       EXPERIMENT_ID,
        "experiment_key":      _key,
        "model_type":          cfg.model_type,
        "num_epochs":          NUM_EPOCHS,
        "batch_size":          BATCH_SIZE,
        "lr_g":                LR_G,
        "lr_d":                LR_D,
        "g_steps":             G_STEPS,
        "label_smooth":        LABEL_SMOOTH,
        "dropout_d":           cfg.dropout_d,
        "spectral_norm_d":     cfg.spectral_norm_d,
        "use_amp":             bool(use_amp),
        "final_loss_G":        round(G_losses[-1], 4),
        "final_loss_D":        round(D_losses[-1], 4),
        "final_balance_ratio": round(G_losses[-1] / (D_losses[-1] + 1e-8), 4),
        "final_D_x":           round(final_dx, 4),
        "final_D_Gz2":         round(final_dgz2, 4),
        "best_loss_G":         round(best_G, 4),
        "best_loss_G_epoch":   best_G_ep,
        "total_train_min":     round(total_min, 1),
        "timestamp":           time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(f'results/{_key}_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved → results/{_key}_summary.json")

    # ── Final wandb logging ───────────────────────────────────────────────────

    # Loss plot
    wandb.log({"final/loss_plot": wandb.Image('outputs/loss_plot.png')})

    # Final 25 generated images (seed 504) — pass file path, not numpy array,
    # to avoid wandb creating temp dirs in Windows TEMP (gets deleted mid-run)
    generate_final_images()
    wandb.log({
        "final/25_generated_images": wandb.Image(
            'outputs/final_25_images.png',
            caption=f"{EXPERIMENT_ID} – seed 504 – 25 generated digits"
        )
    })

    # Run summary — these appear as columns in the wandb project table
    # making it easy to compare experiments side by side
    wandb.run.summary.update({
        "summary/final_loss_G":       G_losses[-1],
        "summary/final_loss_D":       D_losses[-1],
        "summary/best_loss_G":        best_G,
        "summary/best_loss_G_epoch":  best_G_ep,
        "summary/best_loss_D":        best_D,
        "summary/best_loss_D_epoch":  best_D_ep,
        "summary/final_balance_ratio": G_losses[-1] / (D_losses[-1] + 1e-8),
        "summary/total_train_min":    total_min,
        "summary/experiment_id":      EXPERIMENT_ID,
    })

    # Model artifact
    artifact = wandb.Artifact(
        name="mnist-dcgan-generator",
        type="model",
        description=f"{EXPERIMENT_ID}: {EXPERIMENT_NOTE}",
        metadata={
            "experiment_id":   EXPERIMENT_ID,
            "z_dim":           Z_DIM,
            "epochs":          NUM_EPOCHS,
            "lr_G":            LR_G,
            "lr_D":            LR_D,
            "g_steps":         G_STEPS,
            "label_smooth":    LABEL_SMOOTH,
            "final_G_loss":    G_losses[-1],
            "final_D_loss":    D_losses[-1],
            "total_train_min": total_min,
        },
    )
    artifact.add_file(f'results/{_key}_generator.pt')
    artifact.add_file(f'results/{_key}_generator_weights.pt')
    run.log_artifact(artifact)

    wandb.finish()
    print(f"Done! [{EXPERIMENT_ID}] Models saved: generator.pt | generator_weights.pt")
    print(f"Total training time: {total_min:.1f} min")
