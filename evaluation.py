# evaluation.py
#
# Usage:
#   python evaluation.py           → loads generate.pt automatically
#   python evaluation.py EXP-015  → loads generator_weights.pt via config
#
# Both paths save generated_images.png (5×5 grid, seed 504, classes 0-9).

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ── Device ───────────────────────────────────────────────────────────────────
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Model definitions ─────────────────────────────────────────────────────────
# Defined here so evaluation.py never imports training.py (which triggers
# data loading, wandb init, etc. at module level).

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


# ── Auto-detect z_dim from saved model ───────────────────────────────────────
def _infer_z_dim(model):
    """Read z_dim directly from the model's first Linear layer.
    Works for both Generator (fc[0].in_features == z_dim) and
    GeneratorCGAN (fc[0].in_features == z_dim + embed_dim).
    """
    if hasattr(model, 'cgan'):
        # CGANWrapper — unwrap to reach GeneratorCGAN
        inner = model.cgan
        return inner.fc[0].in_features - inner.label_emb.embedding_dim
    elif hasattr(model, 'label_emb'):
        # Bare GeneratorCGAN
        return model.fc[0].in_features - model.label_emb.embedding_dim
    else:
        # Plain DCGAN Generator
        return model.fc[0].in_features


# ── Load model ────────────────────────────────────────────────────────────────
def load_auto():
    """No-arg path: load generate.pt directly.
    generate.pt is a CGANWrapper (or plain Generator) saved by training.py.
    z_dim is inferred from the model weights — no config file needed.
    """
    model = torch.load('./generate.pt', map_location=device, weights_only=False)
    model.to(device)
    model.eval()
    z_dim = _infer_z_dim(model)
    print(f"Loaded generate.pt  (z_dim={z_dim} inferred from model)")
    return model, z_dim


def load_from_config(key):
    """Keyed path: rebuild architecture from config, load generator_weights.pt."""
    from configs import EXPERIMENTS
    cfg = EXPERIMENTS[key]
    print(f"Running: {cfg.experiment_id}")

    if cfg.model_type in ("cgan", "cgan_acgan", "cgan_wgangp"):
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
    return model, cfg.z_dim, cfg


# ── Generate images ───────────────────────────────────────────────────────────
def generate_images(model, z_dim, num_images=25, num_classes=10):
    """Generate num_images samples. Cycles labels 0→9→0... for class diversity."""
    images = []
    np.random.seed(504)
    model._n = 0  # reset CGANWrapper counter for reproducible label cycling
    for i in range(num_images):
        z = torch.randn(1, z_dim, device=device)
        with torch.no_grad():
            # CGANWrapper.forward(z) handles label cycling internally.
            # For bare GeneratorCGAN, pass label explicitly.
            if hasattr(model, 'cgan'):
                img = model(z)                                              # CGANWrapper
            elif hasattr(model, 'label_emb'):
                label = torch.tensor([i % num_classes], device=device)
                img = model(z, label)                                       # bare cGAN
            else:
                img = model(z)                                              # DCGAN
        images.append(img.detach().cpu().numpy().reshape(28, 28))
    return images


# ── Plot — seamless mosaic (no grid borders) ──────────────────────────────────
def plot_images(images, grid_size=5):
    h = w = 28
    canvas = np.empty((h * grid_size, w * grid_size))
    for i in range(grid_size):
        for j in range(grid_size):
            img = images[i * grid_size + j]
            img = (img + 1) / 2                         # [-1,1] → [0,1]
            canvas[i*h:(i+1)*h, j*w:(j+1)*w] = img
    plt.figure(figsize=(4, 4))
    plt.axis("off")
    plt.imshow(canvas, cmap='gray')
    plt.savefig('generated_images.png', bbox_inches='tight')
    plt.close()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # python evaluation.py EXP-015
        model, z_dim, cfg = load_from_config(sys.argv[1])
        num_classes = cfg.num_classes if hasattr(cfg, 'num_classes') else 10
    else:
        # python evaluation.py  (auto-detect from generate.pt)
        model, z_dim = load_auto()
        num_classes = 10

    images = generate_images(model, z_dim, num_images=25, num_classes=num_classes)
    plot_images(images)
    print("Saved generated_images.png")
