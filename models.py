# models.py — all GAN architecture definitions
# Imported by both training.py and (indirectly) evaluation.py so that
# torch.save / torch.load can resolve class names as 'models.ClassName'
# rather than '__main__.ClassName', avoiding unpickling failures.

import torch
import torch.nn as nn


# ── DCGAN ─────────────────────────────────────────────────────────────────────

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
                nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Tanh(),
            )
        else:
            self.conv = nn.Sequential(
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Tanh(),
            )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(x.size(0), 256, 7, 7)
        return self.conv(x)


class Discriminator(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        def _drop():
            return [nn.Dropout(dropout)] if dropout > 0 else []
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True), *_drop(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.net(x)


# ── cGAN ──────────────────────────────────────────────────────────────────────

class GeneratorCGAN(nn.Module):
    """Conditional Generator: (z, class_label) → image."""
    def __init__(self, z_dim=100, num_classes=10, embed_dim=50):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(z_dim + embed_dim, 256 * 7 * 7),
            nn.BatchNorm1d(256 * 7 * 7), nn.ReLU(True),
        )
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        emb = self.label_emb(labels)
        x   = self.fc(torch.cat([z, emb], dim=1)).view(-1, 256, 7, 7)
        return self.conv(x)


class DiscriminatorCGAN(nn.Module):
    """Conditional Discriminator: (image, class_label) → real/fake logit."""
    def __init__(self, num_classes=10, embed_dim=50, dropout=0.3, spectral_norm=False):
        super().__init__()
        sn = nn.utils.spectral_norm if spectral_norm else (lambda x: x)
        self.label_emb  = nn.Embedding(num_classes, embed_dim)
        self.label_proj = sn(nn.Linear(embed_dim, 28 * 28))
        def _drop():
            return [nn.Dropout(dropout)] if dropout > 0 else []
        self.net = nn.Sequential(
            sn(nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True), *_drop(),
            sn(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            sn(nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            nn.Flatten(),
            sn(nn.Linear(256 * 7 * 7, 1)),
        )

    def forward(self, img, labels):
        emb  = self.label_emb(labels)
        lmap = self.label_proj(emb).view(-1, 1, 28, 28)
        return self.net(torch.cat([img, lmap], dim=1))


class DiscriminatorACGAN(nn.Module):
    """ACGAN Discriminator: image → (real/fake logit, class logits)."""
    def __init__(self, num_classes=10, spectral_norm=False, dropout=0.0):
        super().__init__()
        sn = nn.utils.spectral_norm if spectral_norm else (lambda x: x)
        def _drop():
            return [nn.Dropout(dropout)] if dropout > 0 else []
        self.features = nn.Sequential(
            sn(nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.LeakyReLU(0.2, inplace=True), *_drop(),
            sn(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            sn(nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True), *_drop(),
            nn.Flatten(),
        )
        self.adv_head = sn(nn.Linear(256 * 7 * 7, 1))
        self.cls_head = sn(nn.Linear(256 * 7 * 7, num_classes))

    def forward(self, img):
        feat = self.features(img)
        return self.adv_head(feat), self.cls_head(feat)


# ── cGAN WGAN-GP Critic ───────────────────────────────────────────────────────

class CriticCGAN(nn.Module):
    """Conditional Critic for WGAN-GP: (image, class_label) → raw Wasserstein score.
    No BatchNorm (incompatible with gradient penalty); no sigmoid (raw scores expected).
    """
    def __init__(self, num_classes=10, embed_dim=50):
        super().__init__()
        self.label_emb  = nn.Embedding(num_classes, embed_dim)
        self.label_proj = nn.Linear(embed_dim, 28 * 28)
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1),  # raw score — no sigmoid
        )

    def forward(self, img, labels):
        emb  = self.label_emb(labels)
        lmap = self.label_proj(emb).view(-1, 1, 28, 28)
        return self.net(torch.cat([img, lmap], dim=1))


# ── evaluation.py compatibility wrapper ───────────────────────────────────────

class CGANWrapper(nn.Module):
    """Wraps GeneratorCGAN to expose a single-argument forward(z) interface,
    matching what evaluation.py expects (model(z) with no label arg).
    Labels cycle 0→9→0→... on successive calls, so all 10 digits appear
    when evaluation.py generates 25 images in a loop."""
    def __init__(self, cgan, num_classes=10):
        super().__init__()
        self.cgan        = cgan
        self.num_classes = num_classes
        self._n          = 0

    def forward(self, z):
        label = torch.tensor([self._n % self.num_classes], device=z.device)
        self._n += 1
        return self.cgan(z, label)


# ── Weight initialisation (DCGAN convention) ─────────────────────────────────

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
