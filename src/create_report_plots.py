"""
create_report_plots.py — Generate all figures for the PDF report.

Outputs saved to report/report_plots/:
  01_experiment_evolution.png   — balance_ratio across all 15 experiments
  02_ablation_study.png         — effect of each DCGAN improvement
  03_cgan_progression.png       — cGAN experiment metrics comparison
  04_training_loss_curves.png   — G/D loss over epochs (WandB)
  05_balance_stability.png      — balance_ratio over epochs, 3 best runs (WandB)
  06_dx_dgz2_convergence.png    — D_x and D_Gz2 toward 0.5 (WandB)
  07_final_comparison.png       — summary radar/bar comparing submitted models

Usage:
  python create_report_plots.py           # all plots (requires WandB)
  python create_report_plots.py --local   # only local-data plots (no WandB)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ── Output directory ─────────────────────────────────────────────────────────
os.makedirs('report/report_plots', exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi':        150,
    'savefig.dpi':       200,
    'savefig.bbox':      'tight',
    'font.family':       'sans-serif',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.alpha':        0.35,
    'legend.framealpha': 0.9,
    'legend.edgecolor':  '#cccccc',
})

# ── Colour palette ────────────────────────────────────────────────────────────
C_DCGAN   = '#3B82F6'   # blue   — DCGAN family
C_CGAN    = '#F59E0B'   # amber  — cGAN baseline
C_SN      = '#10B981'   # green  — cGAN + SpectralNorm
C_WGAN    = '#8B5CF6'   # purple — WGAN-GP
C_FINAL   = '#EF4444'   # red    — EXP-015 final model
C_NASH    = '#6B7280'   # gray   — balance proxy reference line
C_IDEAL   = '#9CA3AF'   # light gray — ideal 0.5 reference

# ── All experiment final metrics (from training.txt + summary JSONs) ──────────
# Ordered 1–15; EXP-002 and EXP-004 approximated from training.txt notes
ALL_EXPS = [
    # key,   label,       type,     balance, D_x,   D_Gz2, epochs
    ('EXP-001', 'EXP-001\nBaseline',       'dcgan',  8.25,  0.870, 0.100, 50),
    ('EXP-002', 'EXP-002\nG_steps=2',      'dcgan',  2.89,  0.755, 0.236, 50),
    ('EXP-003', 'EXP-003\nLbl Smooth',     'dcgan',  4.80,  0.780, 0.116, 50),
    ('EXP-004', 'EXP-004\nAsym LR',        'dcgan',  4.75,  0.815, 0.175, 50),
    ('EXP-005', 'EXP-005\nCombined',       'dcgan',  1.47,  0.608, 0.291, 50),
    ('EXP-006', 'EXP-006\n+100 ep',        'dcgan',  2.18,  0.667, 0.232, 100),
    ('EXP-007', 'EXP-007\n+Dropout',       'dcgan',  0.62,  0.461, 0.439, 100),
    ('EXP-008', 'EXP-008\n+LR decay',      'dcgan',  0.63,  0.464, 0.435, 100),
    ('EXP-009', 'EXP-009\n+Upsample G',    'dcgan',  0.68,  0.479, 0.420, 100),
    ('EXP-010', 'EXP-010\n+200ep+AMP',     'dcgan',  0.72,  0.487, 0.411, 200),
    ('EXP-011', 'EXP-011\ncGAN base',      'cgan',   0.87,  0.518, 0.374, 100),
    ('EXP-012', 'EXP-012\n+SpectralNorm',  'cgan_sn',1.05,  0.550, 0.337, 100),
    ('EXP-013', 'EXP-013\n+ACGAN',         'cgan',   1.28,  0.615, 0.247, 100),
    ('EXP-014', 'EXP-014\nWGAN-GP',        'wgan',   0.45,  0.510, 0.490, 100),
    ('EXP-015', 'EXP-015\nz256+emb10',     'cgan_sn',0.894, 0.532, 0.378, 100),
]

# Colour map per type
TYPE_COLOR = {
    'dcgan':   C_DCGAN,
    'cgan':    C_CGAN,
    'cgan_sn': C_SN,
    'wgan':    C_WGAN,
}

# Key experiments for ablation / focused plots
KEY_EXPS = {
    'EXP-001': ('Baseline DCGAN',          C_DCGAN),
    'EXP-005': ('+ G_steps + Smooth + LR', C_DCGAN),
    'EXP-007': ('+ Dropout(D)',            C_DCGAN),
    'EXP-011': ('cGAN baseline',           C_CGAN),
    'EXP-012': ('cGAN + SpectralNorm',     C_SN),
    'EXP-014': ('cGAN WGAN-GP',            C_WGAN),
    'EXP-015': ('cGAN z256+emb10 (final)', C_FINAL),
}

exp_dict = {e[0]: e for e in ALL_EXPS}


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Balance ratio evolution across all 15 experiments
# ═════════════════════════════════════════════════════════════════════════════
def plot_experiment_evolution():
    fig, ax = plt.subplots(figsize=(13, 5))

    xs      = np.arange(1, 16)
    balances = [e[3] for e in ALL_EXPS]
    colors   = [TYPE_COLOR[e[2]] for e in ALL_EXPS]
    labels   = [e[0] for e in ALL_EXPS]

    # Draw connecting line first (light gray)
    ax.plot(xs, balances, color='#D1D5DB', lw=1.5, zorder=1)

    # Scatter points coloured by type
    for x, b, c in zip(xs, balances, colors):
        ax.scatter(x, b, color=c, s=90, zorder=3, edgecolors='white', linewidths=0.8)

    # Balance proxy reference (≈1.0 empirically, not a strict theoretical guarantee)
    ax.axhline(1.0, color=C_NASH, lw=1.5, ls='--', label='Balance proxy ≈ 1.0 (empirical target)')

    # Annotate key experiments
    annotations = {
        1:  ('EXP-001\n8.25', 'above'),
        5:  ('EXP-005\n1.47', 'above'),
        7:  ('EXP-007\n0.62 ★', 'below'),
        11: ('EXP-011\n0.87', 'above'),
        12: ('EXP-012\n1.05 ★★', 'above'),
        15: ('EXP-015\n0.89 ★★★', 'below'),
    }
    for idx, (txt, pos) in annotations.items():
        y = balances[idx - 1]
        dy = 0.45 if pos == 'above' else -0.55
        ax.annotate(txt, xy=(idx, y), xytext=(idx, y + dy),
                    ha='center', fontsize=8.5, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color='#6B7280', lw=0.8),
                    color='#111827')

    # Shade DCGAN vs cGAN regions
    ax.axvspan(0.5, 10.5, alpha=0.04, color=C_DCGAN, label='DCGAN experiments')
    ax.axvspan(10.5, 15.5, alpha=0.04, color=C_SN,   label='cGAN experiments')

    # Legend patches
    legend_elements = [
        mpatches.Patch(color=C_DCGAN,  label='DCGAN'),
        mpatches.Patch(color=C_CGAN,   label='cGAN (BCE)'),
        mpatches.Patch(color=C_SN,     label='cGAN + SpectralNorm'),
        mpatches.Patch(color=C_WGAN,   label='cGAN WGAN-GP'),
        plt.Line2D([0],[0], color=C_NASH, ls='--', label='Balance proxy ≈ 1.0'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    ax.set_xlim(0.3, 15.7)
    ax.set_ylim(-0.2, 9.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'EXP-{i:03d}' for i in range(1, 16)],
                       rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('Experiment')
    ax.set_ylabel('Balance Ratio  (G_loss / D_loss)')
    ax.set_title('Balance Ratio Across All 15 Experiments\n'
                 'Balance proxy ≈ 1.0 (empirical heuristic; actual Nash equilibrium is p_g = p_data)', pad=12)

    fig.tight_layout()
    fig.savefig('report/report_plots/01_experiment_evolution.png')
    plt.close(fig)
    print('Saved 01_experiment_evolution.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Ablation study: DCGAN improvement steps
# ═════════════════════════════════════════════════════════════════════════════
def plot_ablation_study():
    # Ordered steps: baseline → EXP-002 → EXP-005 → EXP-007 → EXP-009
    steps = [
        ('Baseline\n(EXP-001)',            8.25, 0.870, 0.100),
        ('+G_steps=2\n(EXP-002)',          2.89, 0.755, 0.236),
        ('+Smooth+AsymLR\n(EXP-005)',      1.47, 0.608, 0.291),
        ('+Dropout(D)\n(EXP-007)',         0.62, 0.461, 0.439),
        ('+Upsample+Conv G\n(EXP-009)',    0.68, 0.479, 0.420),
    ]

    labels   = [s[0] for s in steps]
    balances = [s[1] for s in steps]
    dx_vals  = [s[2] for s in steps]
    dgz2_vals= [s[3] for s in steps]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=False)

    def _bar(ax, vals, ylabel, ideal, title, ylim=None):
        cols = [C_DCGAN] * (len(vals) - 1) + [C_DCGAN]
        cols[-2] = '#1D4ED8'   # EXP-007 highlighted darker
        bars = ax.bar(range(len(vals)), vals, color=cols, edgecolor='white',
                      linewidth=0.8, width=0.6)
        ax.axhline(ideal, color=C_NASH, lw=1.5, ls='--', alpha=0.8,
                   label=f'Ideal = {ideal}')
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8, rotation=15, ha='right')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, pad=8)
        ax.legend(fontsize=8)
        if ylim:
            ax.set_ylim(ylim)
        # Value labels on bars
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02*max(vals),
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    _bar(axes[0], balances,  'Balance Ratio', 1.0, 'Balance Ratio\n(ideal = 1.0)', ylim=(0, 9.5))
    _bar(axes[1], dx_vals,   'D(x)',           0.5, 'D(x) — Confidence on Reals\n(ideal = 0.5)', ylim=(0, 1.05))
    _bar(axes[2], dgz2_vals, 'D(G(z))',        0.5, 'D(G(z)) — Confidence on Fakes\n(ideal = 0.5)', ylim=(0, 0.6))

    fig.suptitle('DCGAN Ablation Study — Effect of Each Improvement',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig('report/report_plots/02_ablation_study.png')
    plt.close(fig)
    print('Saved 02_ablation_study.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 3 — cGAN experiments comparison (grouped bar)
# ═════════════════════════════════════════════════════════════════════════════
def plot_cgan_progression():
    exps = [
        ('DCGAN\n(EXP-007)',              0.62,  0.461, 0.439, C_DCGAN),
        ('cGAN baseline\n(EXP-011)',     0.87,  0.518, 0.374, C_CGAN),
        ('+ SpectralNorm\n(EXP-012)',    1.05,  0.550, 0.337, C_SN),
        ('+ ACGAN\n(EXP-013)',           1.28,  0.615, 0.247, C_CGAN),
        ('WGAN-GP\n(EXP-014)',           0.45,  0.510, 0.490, C_WGAN),
        ('z256+emb10\n(EXP-015 ★)',      0.894, 0.532, 0.378, C_FINAL),
    ]

    labels   = [e[0] for e in exps]
    balances = [e[1] for e in exps]
    dx_vals  = [e[2] for e in exps]
    dgz2_vals= [e[3] for e in exps]
    colors   = [e[4] for e in exps]

    x   = np.arange(len(exps))
    w   = 0.26

    fig, ax = plt.subplots(figsize=(12, 5))

    b1 = ax.bar(x - w, balances,  w, label='Balance ratio (ideal=1.0)', color=colors, alpha=0.90, edgecolor='white')
    b2 = ax.bar(x,     dx_vals,   w, label='D(x) (ideal=0.5)',          color=colors, alpha=0.55, edgecolor='white', hatch='//')
    b3 = ax.bar(x + w, dgz2_vals, w, label='D(G(z)) (ideal=0.5)',       color=colors, alpha=0.30, edgecolor=colors, linewidth=1.2)

    ax.axhline(1.0, color=C_NASH,  lw=1.5, ls='--', label='Balance proxy ≈ 1.0 (empirical target)')
    ax.axhline(0.5, color=C_IDEAL, lw=1.2, ls=':',  label='Ideal D output (0.5)')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Metric Value')
    ax.set_ylim(0, 1.55)
    ax.set_title(
        'cGAN Experiment Progression — Key Metrics Comparison\n'
        'DCGAN achieves best discriminator equilibrium; cGAN offers class conditioning '
        'with a conditioning–diversity trade-off  |  Shaded: balance, hatched: D(x), outline: D(G(z))',
        pad=10
    )
    ax.legend(loc='upper right', fontsize=9, ncol=2)

    # Star annotation on EXP-015
    ax.annotate('Submitted\nmodel', xy=(5 - w, 0.894), xytext=(4.1, 1.35),
                fontsize=9, color=C_FINAL, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_FINAL, lw=1.5))

    fig.tight_layout()
    fig.savefig('report/report_plots/03_cgan_progression.png')
    plt.close(fig)
    print('Saved 03_cgan_progression.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Training loss curves from WandB
# ═════════════════════════════════════════════════════════════════════════════
def _fetch_epoch_history(api, run_id, keys):
    """Fetch epoch-level rows from WandB using scan_history.
    scan_history returns only rows that contain the requested keys,
    avoiding the NaN problem of history(samples=N) which samples
    across all batch-level steps where epoch metrics are absent.
    """
    run  = api.run(f'mnist-dcgan/{run_id}')
    rows = list(run.scan_history(keys=keys))
    if not rows:
        return None
    import pandas as pd
    df = pd.DataFrame(rows)
    df = df.dropna(subset=keys)
    df = df.sort_values('epoch/num').reset_index(drop=True)
    return df


def plot_loss_curves(api):
    """G loss and D loss over epochs for FINAL-007 and EXP-015."""

    runs_to_fetch = {
        'FINAL-007 (DCGAN)': ('5y9nu0xj', C_DCGAN),
        'EXP-015 (Final cGAN)':   ('svj3d3kr', C_FINAL),
        'FINAL-012 (cGAN + SN)':  ('95g8unsj', C_SN),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for run_name, (run_id, c) in runs_to_fetch.items():
        try:
            df = _fetch_epoch_history(
                api, run_id, ['epoch/loss_G', 'epoch/loss_D', 'epoch/num'])
            if df is None or df.empty:
                print(f'  No epoch data for {run_name}'); continue
            epochs = df['epoch/num'].values
            axes[0].plot(epochs, df['epoch/loss_G'].values, color=c, lw=1.8, label=run_name)
            axes[1].plot(epochs, df['epoch/loss_D'].values, color=c, lw=1.8, label=run_name)
            print(f'  Fetched {run_name} ({len(epochs)} epochs)')
        except Exception as ex:
            print(f'  Could not fetch {run_name}: {ex}')

    for ax, title, ylabel in zip(
        axes,
        ['Generator Loss over Training', 'Discriminator Loss over Training'],
        ['G Loss', 'D Loss'],
    ):
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.legend(fontsize=9)

    fig.suptitle('Training Loss Curves — DCGAN (EXP-007) vs cGAN Models\n'
                 'DCGAN achieves best discriminator equilibrium; cGAN provides structured '
                 'generation with a conditioning–diversity trade-off',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig('report/report_plots/04_training_loss_curves.png')
    plt.close(fig)
    print('Saved 04_training_loss_curves.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Balance ratio stability over training epochs
# ═════════════════════════════════════════════════════════════════════════════
def plot_balance_stability(api):
    runs_to_fetch = {
        'FINAL-007 (DCGAN)':    ('5y9nu0xj', C_DCGAN),
        'FINAL-012 (cGAN+SN)':  ('95g8unsj', C_SN),
        'EXP-015 (Final cGAN)': ('svj3d3kr', C_FINAL),
    }

    fig, ax = plt.subplots(figsize=(10, 5))

    for run_name, (run_id, color) in runs_to_fetch.items():
        try:
            df = _fetch_epoch_history(
                api, run_id, ['epoch/balance_ratio', 'epoch/num'])
            if df is None or df.empty:
                print(f'  No epoch data for {run_name}'); continue
            epochs  = df['epoch/num'].values
            balance = np.clip(df['epoch/balance_ratio'].values, 0, 4.0)
            ax.plot(epochs, balance, color=color, lw=2.0, label=run_name, alpha=0.9)
            if len(balance) > 10:
                smooth = np.convolve(balance, np.ones(5)/5, mode='valid')
                ax.plot(epochs[4:], smooth, color=color, lw=3.5, alpha=0.35)
            print(f'  Fetched balance for {run_name} ({len(epochs)} epochs)')
        except Exception as ex:
            print(f'  Could not fetch {run_name}: {ex}')

    ax.axhline(1.0, color=C_NASH, lw=1.8, ls='--', alpha=0.8,
               label='Balance proxy ≈ 1.0 (empirical target)', zorder=1)
    ax.axhspan(0.85, 1.15, alpha=0.05, color=C_NASH,
               label='±15% of Nash (0.85–1.15)')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Balance Ratio  (G_loss / D_loss)')
    ax.set_title('Training Stability — Balance Ratio over Epochs\n'
                 'Thick lines = raw; transparent thick = smoothed (5-ep window)', pad=10)
    ax.set_ylim(0, 3.0)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig('report/report_plots/05_balance_stability.png')
    plt.close(fig)
    print('Saved 05_balance_stability.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 6 — D_x and D_Gz2 convergence to 0.5 (Nash indicator)
# ═════════════════════════════════════════════════════════════════════════════
def plot_dx_dgz2(api):
    runs_to_fetch = {
        'FINAL-007 (DCGAN)':    ('5y9nu0xj', C_DCGAN),
        'FINAL-012 (cGAN+SN)':  ('95g8unsj', C_SN),
        'EXP-015 (Final cGAN)': ('svj3d3kr', C_FINAL),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for run_name, (run_id, color) in runs_to_fetch.items():
        try:
            df = _fetch_epoch_history(
                api, run_id, ['epoch/D_x_mean', 'epoch/D_G_z2_mean', 'epoch/num'])
            if df is None or df.empty:
                print(f'  No epoch data for {run_name}'); continue
            epochs = df['epoch/num'].values
            axes[0].plot(epochs, df['epoch/D_x_mean'].values,   color=color, lw=1.8, label=run_name)
            axes[1].plot(epochs, df['epoch/D_G_z2_mean'].values, color=color, lw=1.8, label=run_name)
            print(f'  Fetched D_x/D_Gz2 for {run_name} ({len(epochs)} epochs)')
        except Exception as ex:
            print(f'  Could not fetch {run_name}: {ex}')

    for ax, title, ylabel in zip(
        axes,
        ['D(x) — Discriminator Confidence on Real Images',
         'D(G(z)) — Discriminator Confidence on Fake Images'],
        ['D(x) probability', 'D(G(z)) probability'],
    ):
        ax.axhline(0.5, color=C_NASH, lw=1.8, ls='--', label='Ideal = 0.5')
        ax.axhspan(0.45, 0.55, alpha=0.06, color=C_NASH)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=9)

    fig.suptitle(
        'Discriminator Output Convergence — D(x) and D(G(z)) over Training\n'
        'Both should converge to 0.5 together for a balanced game. '
        'DCGAN achieves this most closely; cGAN conditioning introduces a '
        'trade-off between class structure and discriminator equilibrium.',
        fontsize=10, fontweight='bold'
    )
    fig.tight_layout()
    fig.savefig('report/report_plots/06_dx_dgz2_convergence.png')
    plt.close(fig)
    print('Saved 06_dx_dgz2_convergence.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 7 — Final model summary: 3-metric comparison bar
# ═════════════════════════════════════════════════════════════════════════════
def plot_final_summary():
    """Clean single bar chart comparing 3 submitted models on all key metrics."""

    models = [
        ('FINAL-007\nDCGAN',         0.616, 0.460, 0.439, C_DCGAN),
        ('FINAL-012\ncGAN + SN',     1.050, 0.550, 0.337, C_SN),
        ('EXP-015\ncGAN z256 ★',     0.894, 0.532, 0.378, C_FINAL),
    ]

    metrics = ['Balance Ratio\n(ideal = 1.0)', 'D(x)\n(ideal = 0.5)', 'D(G(z))\n(ideal = 0.5)']
    ideals  = [1.0, 0.5, 0.5]

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    for ax, metric, ideal, mi in zip(axes, metrics, ideals, range(3)):
        vals   = [m[1 + mi] for m in models]
        labels = [m[0] for m in models]
        colors = [m[4] for m in models]

        bars = ax.bar(range(len(models)), vals, color=colors, edgecolor='white',
                      linewidth=0.8, width=0.55)
        ax.axhline(ideal, color=C_NASH, lw=1.8, ls='--', alpha=0.8, label=f'Ideal = {ideal}')

        for bar, v in zip(bars, vals):
            ypos = bar.get_height() + 0.01
            ax.text(bar.get_x() + bar.get_width()/2, ypos, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(metric, pad=8, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.35)
        ax.legend(fontsize=9)

    # Highlight EXP-015 in each panel
    for ax in axes:
        ax.get_children()  # force render

    fig.suptitle(
        'Final Model Comparison — 3 Submitted Experiments\n'
        'DCGAN achieves the best discriminator equilibrium (D(x), D(G(z)) closest to 0.5), '
        'but cGAN provides structured class conditioning at the cost of reduced intra-class diversity.\n'
        'These metrics capture training balance only — not visual quality or mode collapse.',
        fontsize=9, fontweight='bold', y=1.06
    )
    fig.tight_layout()
    fig.savefig('report/report_plots/07_final_comparison.png')
    plt.close(fig)
    print('Saved 07_final_comparison.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 8 — D_Gz2 trend for baseline vs best (shows training quality)
# ═════════════════════════════════════════════════════════════════════════════
def plot_dgz2_trend(api):
    """D(G(z)) over epochs for the 3 final runs.
    Shows how well G fools D over training.
    FINAL-007: rises from ~0.30 → 0.44 (G steadily improves)
    FINAL-012: stable oscillation ~0.31–0.34 (spectral norm effect)
    EXP-015:   starts high ~0.42, gently declines to ~0.38 (stable cGAN)
    """
    runs_to_fetch = {
        'FINAL-007 (DCGAN)': ('5y9nu0xj', C_DCGAN),
        'FINAL-012 (cGAN + SN)':  ('95g8unsj', C_SN),
        'EXP-015 (Final cGAN)':   ('svj3d3kr', C_FINAL),
    }

    fig, ax = plt.subplots(figsize=(10, 5))

    data_cache = {}
    for run_name, (run_id, color) in runs_to_fetch.items():
        try:
            df = _fetch_epoch_history(
                api, run_id, ['epoch/D_G_z2_mean', 'epoch/num'])
            if df is None or df.empty:
                print(f'  No epoch data for {run_name}'); continue
            epochs = df['epoch/num'].values
            dgz2   = df['epoch/D_G_z2_mean'].values
            ax.plot(epochs, dgz2, color=color, lw=2.0, label=run_name, alpha=0.85)
            # Smoothed trend
            if len(dgz2) > 8:
                smooth = np.convolve(dgz2, np.ones(7)/7, mode='valid')
                ax.plot(epochs[6:], smooth, color=color, lw=3.5, alpha=0.3)
            data_cache[run_name] = (epochs, dgz2, color)
            print(f'  Fetched D_Gz2 trend for {run_name} ({len(epochs)} epochs)')
        except Exception as ex:
            print(f'  Could not fetch {run_name}: {ex}')

    ax.axhline(0.5, color=C_NASH, lw=1.8, ls='--', alpha=0.8, label='Ideal = 0.5')
    ax.axhspan(0.45, 0.55, alpha=0.05, color=C_NASH)

    # Annotate final values from actual data
    for run_name, (epochs, dgz2, color) in data_cache.items():
        final_val = dgz2[-1]
        final_ep  = epochs[-1]
        ax.annotate(f'{final_val:.3f}',
                    xy=(final_ep, final_val),
                    xytext=(final_ep + 2, final_val),
                    fontsize=9, color=color, fontweight='bold', va='center')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('D(G(z)) — Discriminator confidence on fakes')
    ax.set_xlim(0, 108)
    ax.set_ylim(0.1, 0.6)
    ax.set_title('D(G(z)) Over Training\n'
                 'Ideal = 0.5, but only meaningful when D(x) ≈ 0.5 simultaneously\n'
                 '(D(G(z)) → 0.5 from a weak D is not a sign of a good G)',
                 pad=10)
    ax.legend(fontsize=9, loc='lower right')

    fig.tight_layout()
    fig.savefig('report/report_plots/08_dgz2_trend.png')
    plt.close(fig)
    print('Saved 08_dgz2_trend.png')


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 9 — Per-class pixel variance: quantitative intra-class diversity
# ═════════════════════════════════════════════════════════════════════════════
def plot_per_class_diversity():
    """Generate N images per class for two models and measure pixel-level std.
    High std = diverse outputs per class (G uses z effectively).
    Low std  = mode collapse (G ignores z, produces same image per label).

    This directly quantifies the EXP-012 vs EXP-015 mode collapse issue.
    Note: higher variance is better ONLY IF images are recognizable.
    This metric does not replace visual inspection — it complements it.
    """
    import torch
    import torch.nn as nn

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

    def load_gen(weights_path, z_dim, embed_dim):
        g = GeneratorCGAN(z_dim=z_dim, num_classes=10, embed_dim=embed_dim).to(device)
        g.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        g.eval()
        return g

    models_cfg = {
        'FINAL-012\n(mode collapse)':
            ('results/FINAL-012_generator_weights.pt', 100, 50, C_SN),
        'EXP-015\n(diversity fixed)':
            ('results/EXP-015_generator_weights.pt',   256, 10, C_FINAL),
    }

    N_SAMPLES = 64   # images per class per model
    digit_labels = [str(i) for i in range(10)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, (model_name, (wpath, z_dim, emb_dim, color)) in zip(axes, models_cfg.items()):
        try:
            gen = load_gen(wpath, z_dim, emb_dim)
        except Exception as e:
            ax.set_title(f'{model_name}\n(load failed: {e})')
            continue

        class_stds = []
        torch.manual_seed(42)
        with torch.no_grad():
            for cls in range(10):
                z      = torch.randn(N_SAMPLES, z_dim, device=device)
                labels = torch.full((N_SAMPLES,), cls, dtype=torch.long, device=device)
                imgs   = gen(z, labels)           # (N, 1, 28, 28) in [-1, 1]
                # Per-pixel std across the N samples, then mean over all pixels
                pixel_std = imgs.std(dim=0).mean().item()
                class_stds.append(pixel_std)

        bars = ax.bar(range(10), class_stds, color=color, edgecolor='white',
                      linewidth=0.8, width=0.65, alpha=0.85)
        mean_std = np.mean(class_stds)
        ax.axhline(mean_std, color='#374151', lw=1.5, ls='--',
                   label=f'Mean = {mean_std:.4f}')

        # Value labels
        for bar, v in zip(bars, class_stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=7.5)

        ax.set_xticks(range(10))
        ax.set_xticklabels([f'Digit {i}' for i in range(10)], rotation=30, ha='right', fontsize=9)
        ax.set_title(model_name, fontsize=12, pad=8)
        ax.set_ylabel('Mean pixel std across 64 samples')
        ax.legend(fontsize=9)
        print(f'  {model_name.strip()}: mean std = {mean_std:.4f}')

    fig.suptitle(
        'Per-Class Intra-Class Diversity — Pixel Std across 64 Generated Samples per Digit\n'
        'Higher std = generator uses noise z effectively (diverse outputs)  '
        '|  Lower std = mode collapse (same image per class regardless of z)\n'
        'Note: this metric complements visual inspection — high variance only good if digits are recognizable',
        fontsize=10, fontweight='bold', y=1.04
    )
    fig.tight_layout()
    fig.savefig('report/report_plots/09_per_class_diversity.png')
    plt.close(fig)
    print('Saved 09_per_class_diversity.png')


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    local_only = '--local' in sys.argv

    print('Generating local-data plots...')
    plot_experiment_evolution()
    plot_ablation_study()
    plot_cgan_progression()
    plot_final_summary()
    plot_per_class_diversity()

    if not local_only:
        print('\nFetching WandB training curves...')
        try:
            from dotenv import load_dotenv
            load_dotenv()
            import wandb
            api = wandb.Api(timeout=30)
            plot_loss_curves(api)
            plot_balance_stability(api)
            plot_dx_dgz2(api)
            plot_dgz2_trend(api)
        except Exception as e:
            print(f'WandB section skipped: {e}')
            print('Run with a valid WANDB_API_KEY in .env, or use --local for local plots only.')
    else:
        print('\n--local flag set: skipping WandB plots.')

    print(f'\nAll plots saved to report/report_plots/')
    print('Files:')
    for f in sorted(os.listdir('report_plots')):
        size = os.path.getsize(f'report/report_plots/{f}') // 1024
        print(f'  {f}  ({size} KB)')
