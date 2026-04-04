# configs.py
# ─────────────────────────────────────────────────────────────────────────────
# All experiment configurations in one place.
# To reproduce any experiment:
#   python training.py EXP-001
#   python training.py EXP-007
#   python training.py EXP-011   (cGAN baseline)
#   python training.py EXP-012   (cGAN + Spectral Norm)
#   python training.py EXP-013   (cGAN + ACGAN auxiliary classifier)
# ─────────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ExperimentConfig:
    # ── Identity ──────────────────────────────────────────────────────────────
    experiment_id:   str = ""
    experiment_note: str = ""

    # ── Core hyperparameters ──────────────────────────────────────────────────
    z_dim:        int   = 100
    batch_size:   int   = 128
    num_epochs:   int   = 50
    lr_g:         float = 0.0002
    lr_d:         float = 0.0002
    betas:        Tuple[float, float] = (0.5, 0.999)
    image_size:   int   = 28
    g_steps:      int   = 1       # G updates per single D update
    label_smooth: float = 1.0     # 1.0 = no smoothing

    # ── Architecture flags ────────────────────────────────────────────────────
    dropout_d:       float = 0.0   # 0.0 = no dropout in D; 0.3 = with dropout
    use_upsample_g:  bool  = False  # False = ConvTranspose2d; True = Upsample+Conv2d
    spectral_norm_d: bool  = False  # True = wrap D conv/linear with spectral_norm

    # ── LR scheduler ─────────────────────────────────────────────────────────
    use_schedulers: bool  = False
    lr_step:        int   = 25
    lr_gamma:       float = 0.5

    # ── Speed ─────────────────────────────────────────────────────────────────
    use_amp: bool = False          # mixed precision (GPU only)

    # ── Model type ────────────────────────────────────────────────────────────
    model_type:  str   = "dcgan"   # "dcgan" | "cgan" | "cgan_acgan" | "cgan_wgangp"
    num_classes: int   = 10        # used by cgan / cgan_acgan / cgan_wgangp
    embed_dim:   int   = 50        # class embedding size for cgan
    aux_lambda:  float = 0.0       # auxiliary classifier loss weight (cgan_acgan only)

    # ── WGAN-GP ───────────────────────────────────────────────────────────────
    lambda_gp:   float = 0.0       # gradient penalty coefficient (10.0 recommended)
    n_critic:    int   = 1          # critic updates per generator update (5 for WGAN)
    use_wgan:    bool  = False      # True = Wasserstein loss; False = BCE

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset:     str   = "mnist"    # "mnist" | "fashion_mnist"


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
EXPERIMENTS: dict[str, ExperimentConfig] = {

    # ── DCGAN experiments (EXP-001 → EXP-010) ────────────────────────────────

    "EXP-001": ExperimentConfig(
        experiment_id   = "EXP-001 | Baseline DCGAN",
        experiment_note = "Baseline — no modifications from default",
        lr_g=0.0002, lr_d=0.0002, g_steps=1, label_smooth=1.0,
        num_epochs=50, batch_size=128,
    ),

    "EXP-002": ExperimentConfig(
        experiment_id   = "EXP-002 | 2:1 Generator Updates",
        experiment_note = "G trains twice per D step (G_STEPS=2)",
        lr_g=0.0002, lr_d=0.0002, g_steps=2, label_smooth=1.0,
        num_epochs=50, batch_size=128,
    ),

    "EXP-003": ExperimentConfig(
        experiment_id   = "EXP-003 | Label Smoothing",
        experiment_note = "Real labels = 0.9 instead of 1.0",
        lr_g=0.0002, lr_d=0.0002, g_steps=1, label_smooth=0.9,
        num_epochs=50, batch_size=128,
    ),

    "EXP-004": ExperimentConfig(
        experiment_id   = "EXP-004 | Asymmetric Learning Rates",
        experiment_note = "LR_D halved to 0.0001 — D learns slower than G",
        lr_g=0.0002, lr_d=0.0001, g_steps=1, label_smooth=1.0,
        num_epochs=50, batch_size=128,
    ),

    "EXP-005": ExperimentConfig(
        experiment_id   = "EXP-005 | Combined: G_STEPS=2 + Label Smooth + Asym LR",
        experiment_note = "All three single-change fixes combined",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=50, batch_size=128,
    ),

    "EXP-006": ExperimentConfig(
        experiment_id   = "EXP-006 | EXP-005 Config + 100 Epochs",
        experiment_note = "EXP-005 extended to 100 epochs",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=128,
    ),

    "EXP-007": ExperimentConfig(
        experiment_id   = "EXP-007 | EXP-006 Config + Dropout(0.3) in D",
        experiment_note = "Dropout(0.3) after each LeakyReLU block in Discriminator",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=128, dropout_d=0.3,
    ),

    "EXP-008": ExperimentConfig(
        experiment_id   = "EXP-008 | EXP-007 Config + LR Decay Scheduler",
        experiment_note = "EXP-007 + StepLR decay (step=25, gamma=0.5) on both G and D",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=128, dropout_d=0.3,
        use_schedulers=True, lr_step=25, lr_gamma=0.5,
    ),

    "EXP-009": ExperimentConfig(
        experiment_id   = "EXP-009 | Upsample+Conv2d in G (no checkerboard)",
        experiment_note = "Replace ConvTranspose2d with Upsample+Conv2d in Generator",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=128, dropout_d=0.3,
        use_upsample_g=True,
    ),

    "EXP-010": ExperimentConfig(
        experiment_id   = "EXP-010 | EXP-009 Architecture + 200 Epochs + AMP + Batch256",
        experiment_note = "EXP-009 arch, 200 epochs, mixed precision (AMP), batch size 256",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=200, batch_size=256, dropout_d=0.3,
        use_upsample_g=True, use_amp=True,
    ),

    # ── cGAN experiments (EXP-011 → EXP-013) ─────────────────────────────────

    "EXP-011": ExperimentConfig(
        experiment_id   = "EXP-011 AG | Conditional GAN (cGAN) on MNIST",
        experiment_note = "Class-conditioned generation — guarantees all 10 digits visible",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=256, dropout_d=0.3,
        use_upsample_g=True, use_amp=True,
        model_type="cgan", num_classes=10, embed_dim=50,
    ),

    "EXP-012": ExperimentConfig(
        experiment_id   = "EXP-012 AG | cGAN + Spectral Normalization in D",
        experiment_note = "Replace Dropout(0.3) with spectral_norm on all D layers — fixes D_Gz2 drift",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=256, dropout_d=0.0,
        use_upsample_g=True, use_amp=True,
        model_type="cgan", num_classes=10, embed_dim=50,
        spectral_norm_d=True,
    ),

    "EXP-013": ExperimentConfig(
        experiment_id   = "EXP-013 AG | cGAN + ACGAN Auxiliary Classifier",
        experiment_note = "D predicts class label (aux loss) — forces G to produce recognizable digits",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=256, dropout_d=0.0,
        use_upsample_g=True, use_amp=True,
        model_type="cgan_acgan", num_classes=10, embed_dim=50,
        spectral_norm_d=True, aux_lambda=1.0,
    ),

    "EXP-014": ExperimentConfig(
        experiment_id   = "EXP-014 AG | Conditional WGAN-GP on MNIST",
        experiment_note = "Wasserstein loss + gradient penalty, n_critic=5, betas=(0,0.9) — addresses gradient vanishing and mode collapse",
        lr_g=0.0001, lr_d=0.0001, betas=(0.0, 0.9),
        num_epochs=100, batch_size=256,
        use_upsample_g=True, use_amp=False,  # AMP incompatible with GP autograd
        model_type="cgan_wgangp", num_classes=10, embed_dim=50,
        use_wgan=True, lambda_gp=10.0, n_critic=5,
    ),

    # ── EXP-015: Fix intra-class mode collapse in FINAL-012 ──────────────────
    # FINAL-012 ignores z (same digit shape per class regardless of noise).
    # Root cause: embed_dim=50 dominates z_dim=100 in the FC layer.
    # Fix: drop embed_dim to 10, raise z_dim to 256 → noise wins, diversity returns.

    "EXP-015": ExperimentConfig(
        experiment_id   = "EXP-015 AG | cGAN — fix intra-class collapse (z256 + emb10)",
        experiment_note = "embed_dim 50→10, z_dim 100→256: noise dominates label so each class generates diverse samples",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=256, dropout_d=0.0,
        use_upsample_g=True, use_amp=True,
        model_type="cgan", num_classes=10, embed_dim=10,
        spectral_norm_d=True, z_dim=256,
    ),

    # ── FINAL RUNS ────────────────────────────────────────────────────────────
    # Clean re-runs of the three best experiments on the cluster GPU.
    # Identical hyperparameters to originals — "FINAL" prefix makes them
    # clearly distinct in wandb from earlier exploratory runs.

    "FINAL-007": ExperimentConfig(
        experiment_id   = "FINAL | EXP-007 | Best DCGAN — Dropout in D",
        experiment_note = "Best DCGAN: Nash equilibrium (balance=0.62), Dropout(0.3) regularises D",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=128, dropout_d=0.3,
    ),

    "FINAL-012": ExperimentConfig(
        experiment_id   = "FINAL | EXP-012 | Best cGAN — Spectral Norm",
        experiment_note = "Best cGAN: true Nash equilibrium (~1.0), spectral norm on D, all 10 digits guaranteed",
        lr_g=0.0002, lr_d=0.0001, g_steps=2, label_smooth=0.9,
        num_epochs=100, batch_size=256, dropout_d=0.0,
        use_upsample_g=True, use_amp=True,
        model_type="cgan", num_classes=10, embed_dim=50,
        spectral_norm_d=True,
    ),

    "FINAL-014": ExperimentConfig(
        experiment_id   = "FINAL | EXP-014 | cGAN WGAN-GP",
        experiment_note = "Wasserstein GAN variation: gradient penalty, n_critic=5, no BCE — alternative loss function",
        lr_g=0.0001, lr_d=0.0001, betas=(0.0, 0.9),
        num_epochs=100, batch_size=256,
        use_upsample_g=True, use_amp=False,
        model_type="cgan_wgangp", num_classes=10, embed_dim=50,
        use_wgan=True, lambda_gp=10.0, n_critic=5,
    ),

}
