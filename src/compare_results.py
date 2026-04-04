#!/usr/bin/env python3
"""
compare_results.py — reads results/*_summary.json and prints a ranked comparison table.

Run after experiments complete:
    python compare_results.py

Ranks experiments by closest to Nash equilibrium (balance_ratio nearest 1.0).
"""
import json
import glob

files = sorted(glob.glob('results/*_summary.json'))
if not files:
    print("No results found in results/. Run experiments first.")
    exit(1)

rows = []
for f in files:
    with open(f) as fp:
        rows.append(json.load(fp))

# Sort by distance from Nash equilibrium (balance_ratio = 1.0 is ideal)
rows.sort(key=lambda r: abs(r['final_balance_ratio'] - 1.0))

# ── Table ─────────────────────────────────────────────────────────────────────
COL = "{:<10} {:<14} {:>9} {:>7} {:>7} {:>8} {:>8} {:>7} {:>9}"
header = COL.format("EXP", "model_type", "balance", "D_x", "D_Gz2", "G_loss", "D_loss", "epochs", "time(min)")
sep    = "─" * len(header)

print()
print(sep)
print(header)
print(sep)
for r in rows:
    key = r.get('experiment_key', '?')
    print(COL.format(
        key,
        r['model_type'],
        f"{r['final_balance_ratio']:.3f}",
        f"{r['final_D_x']:.3f}",
        f"{r['final_D_Gz2']:.3f}",
        f"{r['final_loss_G']:.3f}",
        f"{r['final_loss_D']:.3f}",
        r['num_epochs'],
        f"{r['total_train_min']:.1f}",
    ))
print(sep)
print()
print("  balance_ratio → ideal = 1.0  (Nash equilibrium)")
print("  D_x           → ideal = 0.5  (D uncertain on real images)")
print("  D_Gz2         → ideal = 0.5  (D uncertain on fake images)")
print()

# ── Winner ────────────────────────────────────────────────────────────────────
best = rows[0]
print(f"BEST (closest to Nash):  {best['experiment_key']}  —  {best['experiment_id']}")
print(f"  balance={best['final_balance_ratio']:.3f}   D_x={best['final_D_x']:.3f}   D_Gz2={best['final_D_Gz2']:.3f}   time={best['total_train_min']:.1f} min")
print()
print(f"To use this model for submission:")
print(f"  cp results/{best['experiment_key']}_generator.pt        generator.pt")
print(f"  cp results/{best['experiment_key']}_generator_weights.pt generator_weights.pt")
print(f"  cp results/{best['experiment_key']}_generate.pt         generate.pt")
print(f"  python evaluation.py {best['experiment_key']}")
