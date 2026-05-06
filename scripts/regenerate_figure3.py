"""
Regenerate paper/figures/figure3_beta_drift.pdf from the actual walk-forward
results stored in results/tables/table3_beta_drift_quartile.csv.

Run from the project root:
    .venv/bin/python scripts/regenerate_figure3.py
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV  = ROOT / "results" / "tables" / "table3_beta_drift_quartile.csv"
OUT  = ROOT / "paper" / "figures" / "figure3_beta_drift.pdf"

df = pd.read_csv(CSV)
print("Loaded table3:")
print(df.to_string(index=False))

quartiles   = df["Quartile"].tolist()
ols_sharpe  = df["Mean Sharpe (OLS)"].tolist()
kal_sharpe  = df["Mean Sharpe (Kalman)"].tolist()
delta_sr    = df["Sharpe Improvement"].tolist()
drift_range = df["Drift Rate Range (monthly)"].tolist()

x      = np.arange(len(quartiles))
colours = ["#dc2626" if v < 0 else "#16a34a" for v in delta_sr]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

# ── Left panel: Sharpe improvement bars ─────────────────────────────────────
ax = axes[0]
bars = ax.bar(x, delta_sr, color=colours, edgecolor="white", linewidth=0.8, width=0.55)
ax.axhline(0, color="#9ca3af", linewidth=0.9, linestyle="--")

for bar, val in zip(bars, delta_sr):
    ypos = val - 0.12 if val < 0 else val + 0.06
    ax.text(bar.get_x() + bar.get_width() / 2, ypos,
            f"{val:+.3f}", ha="center", va="top" if val < 0 else "bottom",
            fontsize=9, fontweight="bold", color="#374151")

ax.set_xticks(x)
ax.set_xticklabels(quartiles, fontsize=9)
ax.set_xlabel("β-Drift Quartile", fontsize=10)
ax.set_ylabel("Sharpe Improvement (Kalman − OLS)", fontsize=10)
ax.set_title("Sharpe Improvement by β-Drift Quartile", fontsize=11, pad=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="y", labelsize=9)

# ── Right panel: Absolute Sharpe by quartile ─────────────────────────────────
ax2 = axes[1]
width = 0.35
bars_ols = ax2.bar(x - width / 2, ols_sharpe, width=width,
                   color="#6b7280", alpha=0.85, edgecolor="white",
                   linewidth=0.8, label="OLS (Static)")
bars_kal = ax2.bar(x + width / 2, kal_sharpe, width=width,
                   color="#2563eb", alpha=0.85, edgecolor="white",
                   linewidth=0.8, label="Kalman (Dynamic)")

ax2.axhline(0, color="#9ca3af", linewidth=0.9, linestyle="--")
ax2.set_xticks(x)
ax2.set_xticklabels(quartiles, fontsize=9)
ax2.set_xlabel("β-Drift Quartile", fontsize=10)
ax2.set_ylabel("Fold-Mean Annualised Sharpe Ratio", fontsize=10)
ax2.set_title("Absolute Sharpe by β-Drift Quartile", fontsize=11, pad=8)
ax2.legend(fontsize=9, framealpha=0.7)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.tick_params(axis="y", labelsize=9)

fig.text(0.5, 0.0,
         "Q1 = slowest β-drift  ·  Q4 = fastest β-drift  ·  "
         "Improvement = Kalman Sharpe − OLS Sharpe (negative = Kalman underperforms)",
         ha="center", fontsize=8, color="#6b7280")

fig.suptitle("Figure 3 — Sharpe Improvement vs β-Drift Rate Quartile",
             fontsize=12, y=1.01, fontweight="bold")

plt.tight_layout()
fig.savefig(OUT, format="pdf", bbox_inches="tight", dpi=150)
print(f"\nSaved: {OUT}")
