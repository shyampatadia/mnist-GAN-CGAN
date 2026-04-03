# evaluation.py
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from configs import EXPERIMENTS

# ── Device ───────────────────────────────────────────────────────────────────
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Load experiment config ────────────────────────────────────────────────────
_key = sys.argv[1] if len(sys.argv) > 1 else "EXP-011"
cfg  = EXPERIMENTS[_key]
print(f"Running: {cfg.experiment_id}")

# ── Generator definitions — mirrors training.py ───────────────────────────────
# Defined here directly so evaluation.py is self-contained and never triggers
# training.py's module-level setup code (data loading, wandb, etc.)

class Generator(nn.Module):
    def __init__(self, z_dim=100, use_upsample=False):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7), nn.ReLU(True),
        )
        if use_upsample:
            self.conv = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(256, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(128, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 1, 3, 1, 1, bias=False), nn.Tanh(),
            )
        else:
            self.conv = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 1, 3, 1, 1, bias=False), nn.Tanh(),
            )

    def forward(self, x):
        return self.conv(self.fc(x).view(x.size(0), 256, 7, 7))


class GeneratorCGAN(nn.Module):
    def __init__(self, z_dim=100, num_classes=10, embed_dim=50):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(z_dim + embed_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7), nn.ReLU(True),
        )
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 1, 3, 1, 1, bias=False), nn.Tanh(),
        )

    def forward(self, z, labels):
        emb = self.label_emb(labels)
        x   = self.fc(torch.cat([z, emb], dim=1)).view(-1, 256, 7, 7)
        return self.conv(x)


# ── Load model from state_dict ────────────────────────────────────────────────
def load_model():
    '''Rebuild generator from saved weights — avoids pickle class-lookup errors
    that occur when torch.load tries to find __main__.GeneratorCGAN.'''
    if cfg.model_type in ("cgan", "cgan_acgan"):
        model = GeneratorCGAN(
            z_dim=cfg.z_dim, num_classes=cfg.num_classes, embed_dim=cfg.embed_dim,
        )
    else:
        model = Generator(z_dim=cfg.z_dim, use_upsample=cfg.use_upsample_g)

    model.load_state_dict(
        torch.load('./generator_weights.pt', weights_only=True, map_location=device)
    )
    model.to(device)
    model.eval()
    return model


def generate_images(model, num_images):
    '''Generate images. For cGAN models, cycles labels 0-9 so all digits appear.'''
    images = []
    np.random.seed(504)
    for i in range(num_images):
        z = torch.randn(1, cfg.z_dim, device=device)
        if cfg.model_type in ("cgan", "cgan_acgan"):
            label = torch.tensor([i % cfg.num_classes], device=device)
            img = model(z, label).detach().cpu().numpy().reshape(28, 28)
        else:
            img = model(z).detach().cpu().numpy().reshape(28, 28)
        images.append(img)
    return images


def plot_images(images, grid_size):
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10), tight_layout=True)
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(images[i], cmap='gray')
        ax.axis("off")
    plt.savefig('generated_images.png', bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    model  = load_model()
    images = generate_images(model, 25)
    plot_images(images, 5)
    print("Saved generated_images.png")
