"""
Regenerate all paper figures as clean matplotlib PDFs.

Replaces the Chromium/Plotly-exported PDFs (which had MathJax artifacts)
with vector PDFs produced natively by matplotlib.

Usage:
    python scripts/regenerate_figures_matplotlib.py
"""

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/Users/poojamohan/Desktop/stat arb engine")
RESULTS_PKL = ROOT / "results" / "walk_forward_results.pkl"
TABLE3_CSV  = ROOT / "results" / "tables" / "table3_beta_drift_quartile.csv"
FIGURES_DIR = ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Style — Times-Roman compatible, journal-ready
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":          9,
    "axes.titlesize":     9,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "lines.linewidth":    1.2,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linewidth":     0.5,
})

# Colour palette consistent with paper
COLOURS = {
    "ols":             "#6b7280",
    "kalman":          "#2563eb",
    "kalman_hmm":      "#16a34a",
    "ols_capped":      "#f59e0b",
    "kalman_adaptive": "#7c3aed",
    "kalman_vgate":    "#0891b2",
}
LABELS = {
    "ols":             "OLS — Static (A)",
    "kalman":          "Kalman — Dynamic (B)",
    "kalman_hmm":      "Kalman + HMM (C)",
    "ols_capped":      "OLS + 3d cap (D)",
    "kalman_adaptive": "Adaptive-δ Kalman (E)",
    "kalman_vgate":    "Kalman + Var Gate (F)",
}
DASHES = {
    "ols":             (4, 2),
    "kalman":          (),
    "kalman_hmm":      (),
    "ols_capped":      (2, 2),
    "kalman_adaptive": (6, 2, 2, 2),
    "kalman_vgate":    (3, 1),
}

# Regime shading bands
REGIME_BANDS = [
    ("2020-02-19", "2020-03-23", "#dc2626", 0.07, "COVID Crash"),
    ("2022-01-03", "2022-10-13", "#f59e0b", 0.07, "Rate-Hike Cycle"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_pooled_equity(results, branch_key):
    """Concatenate fold equity curves, normalise to 100 at start."""
    result = results[branch_key]
    parts = []
    for fold in result.fold_results:
        eq = fold.metrics.equity_curve
        if eq is not None and len(eq) > 0:
            parts.append(eq)
    if not parts:
        return None
    full = pd.concat(parts).sort_index()
    full = full[~full.index.duplicated(keep="last")]
    return full / full.iloc[0] * 100


def build_pooled_drawdown(results, branch_key):
    """Compute drawdown series from concatenated daily returns."""
    result = results[branch_key]
    parts = []
    for fold in result.fold_results:
        dr = fold.metrics.daily_returns
        if dr is not None and len(dr) > 0:
            parts.append(dr)
    if not parts:
        return None
    returns = pd.concat(parts).sort_index()
    returns = returns[~returns.index.duplicated(keep="last")]
    cumulative = (1 + returns).cumprod()
    rolling_peak = cumulative.cummax()
    drawdown = (cumulative - rolling_peak) / rolling_peak * 100
    return drawdown


def add_regime_bands(ax):
    """Shade COVID crash and rate-hike cycle."""
    for start, end, colour, alpha, label in REGIME_BANDS:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   color=colour, alpha=alpha, zorder=0, label=f"_{label}")
    # Add text annotations at top
    ylo, yhi = ax.get_ylim()
    span = yhi - ylo
    ax.text(pd.Timestamp("2020-02-19"), yhi - 0.04*span,
            "COVID\nCrash", fontsize=6, color="#dc2626",
            va="top", ha="left", style="italic")
    ax.text(pd.Timestamp("2022-01-03"), yhi - 0.04*span,
            "Rate-Hike\nCycle", fontsize=6, color="#c2710c",
            va="top", ha="left", style="italic")


# ---------------------------------------------------------------------------
# Figure 1 — Pooled OOS equity curves (main three branches A/B/C)
# ---------------------------------------------------------------------------

def make_figure1(results):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    main_branches = ["ols", "kalman", "kalman_hmm"]
    for branch in main_branches:
        if branch not in results:
            continue
        eq = build_pooled_equity(results, branch)
        if eq is None:
            continue
        lw = 1.4 if branch in ("kalman", "kalman_hmm") else 1.0
        ax.plot(eq.index, eq.values,
                color=COLOURS[branch],
                dashes=DASHES[branch],
                linewidth=lw,
                label=LABELS[branch],
                zorder=3)

    ax.set_ylabel("Normalised NAV (base = 100)")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=6))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # Regime shading
    add_regime_bands(ax)

    ax.legend(loc="lower left", framealpha=0.9, ncol=1)
    ax.set_title("Figure 1 — Pooled OOS Equity Curves: OLS vs Kalman", pad=6)
    fig.tight_layout()
    out = FIGURES_DIR / "figure1_equity_curves.pdf"
    fig.savefig(str(out))
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 1b — Drawdown comparison
# ---------------------------------------------------------------------------

def make_figure1b(results):
    main_branches = ["ols", "kalman", "kalman_hmm"]
    n = len([b for b in main_branches if b in results])
    fig, axes = plt.subplots(n, 1, figsize=(5.5, 1.4 * n), sharex=True)
    if n == 1:
        axes = [axes]

    ax_idx = 0
    for branch in main_branches:
        if branch not in results:
            continue
        ax = axes[ax_idx]
        dd = build_pooled_drawdown(results, branch)
        if dd is None:
            ax_idx += 1
            continue

        ax.fill_between(dd.index, dd.values, 0,
                        color=COLOURS[branch], alpha=0.35, zorder=2)
        ax.plot(dd.index, dd.values,
                color=COLOURS[branch], linewidth=0.8, zorder=3)
        ax.set_ylabel("DD (%)", fontsize=7)
        ax.set_title(LABELS[branch], fontsize=8, pad=3)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        ax_idx += 1

    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b '%y"))
    axes[-1].xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=6))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=30, ha="right")

    fig.suptitle("Figure 1b — Pooled OOS Drawdown", y=1.01, fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "figure1b_drawdown.pdf"
    fig.savefig(str(out))
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 2 — Bootstrap Sharpe distributions (box plots)
# ---------------------------------------------------------------------------

def make_figure2(results):
    rng = np.random.default_rng(42)
    n_boot = 1000

    def sharpe(r): return np.mean(r) / np.std(r, ddof=1) * np.sqrt(252) if np.std(r, ddof=1) > 0 else 0.0

    boot_data = {}
    point_est = {}
    for branch in ["ols", "kalman", "kalman_hmm"]:
        if branch not in results:
            continue
        parts = []
        for fold in results[branch].fold_results:
            dr = fold.metrics.daily_returns
            if dr is not None and len(dr) > 0:
                parts.append(dr)
        if not parts:
            continue
        arr = pd.concat(parts).sort_index().dropna().values
        boot_data[branch] = np.array([
            sharpe(rng.choice(arr, size=len(arr), replace=True))
            for _ in range(n_boot)
        ])
        point_est[branch] = sharpe(arr)

    fig, ax = plt.subplots(figsize=(4.0, 3.0))

    positions = list(range(len(boot_data)))
    labels_order = list(boot_data.keys())

    bp = ax.boxplot(
        [boot_data[b] for b in labels_order],
        positions=positions,
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
    )
    for patch, branch in zip(bp["boxes"], labels_order):
        patch.set_facecolor(COLOURS[branch])
        patch.set_alpha(0.5)

    # Point estimates
    for pos, branch in zip(positions, labels_order):
        ax.scatter([pos], [point_est[branch]], color=COLOURS[branch],
                   zorder=5, s=30, marker="D", label=LABELS[branch])

    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[b] for b in labels_order], rotation=15, ha="right", fontsize=7)
    ax.set_ylabel("Annualised Sharpe Ratio")
    ax.set_title("Figure 2 — Bootstrap Sharpe Distributions\n(B = 1,000, i.i.d. pooled daily returns)", fontsize=8)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    out = FIGURES_DIR / "figure2_bootstrap_sharpe.pdf"
    fig.savefig(str(out))
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure 3 — β-drift quartile Sharpe
# ---------------------------------------------------------------------------

def make_figure3(table3_df):
    # Detect columns
    cols = table3_df.columns.tolist()
    # Typical columns: Quartile, Drift Range, N Pairs, Mean Sharpe (OLS), Mean Sharpe (Kalman), Delta SR
    q_col = cols[0]
    ols_col = [c for c in cols if "OLS" in c or "ols" in c.lower()]
    kal_col = [c for c in cols if "Kalman" in c and "OLS" not in c]
    delta_col = [c for c in cols if "Delta" in c or "delta" in c.lower() or "Δ" in c or "SR" in c]

    if not ols_col or not kal_col:
        print(f"Warning: could not identify OLS/Kalman columns. Available: {cols}")
        return None

    ols_col = ols_col[0]
    kal_col = kal_col[0]
    quartiles = table3_df[q_col].astype(str).tolist()
    x = np.arange(len(quartiles))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.0))

    # Left: grouped bar — OLS vs Kalman Sharpe per quartile
    ax1.bar(x - width/2, table3_df[ols_col], width,
            color=COLOURS["ols"], alpha=0.8, label="OLS (A)")
    ax1.bar(x + width/2, table3_df[kal_col], width,
            color=COLOURS["kalman"], alpha=0.8, label="Kalman (B)")
    ax1.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(quartiles)
    ax1.set_xlabel("β-Drift Quartile (Q1=slowest, Q4=fastest)")
    ax1.set_ylabel("Fold-Mean Sharpe Ratio")
    ax1.set_title("Mean Sharpe by β-Drift Quartile", fontsize=8)
    ax1.legend(fontsize=7)

    # Right: ΔSR = Kalman − OLS
    if delta_col:
        delta_col = delta_col[0]
        delta_vals = table3_df[delta_col].values
    else:
        delta_vals = table3_df[kal_col].values - table3_df[ols_col].values

    bar_colours = [COLOURS["positive"] if v >= 0 else COLOURS.get("negative", "#dc2626")
                   for v in delta_vals]
    # define positive/negative colours
    bar_colours = ["#16a34a" if v >= 0 else "#dc2626" for v in delta_vals]

    bars = ax2.bar(x, delta_vals, color=bar_colours, alpha=0.8)
    for bar, val in zip(bars, delta_vals):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 val + (0.03 if val >= 0 else -0.05),
                 f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top",
                 fontsize=7)
    ax2.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(quartiles)
    ax2.set_xlabel("β-Drift Quartile (Q1=slowest, Q4=fastest)")
    ax2.set_ylabel("ΔSR (Kalman − OLS)")
    ax2.set_title("Sharpe Improvement (Kalman vs OLS)", fontsize=8)

    fig.suptitle("Figure 3 — Sharpe Ratio by β-Drift Rate Quartile", y=1.02, fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "figure3_beta_drift.pdf"
    fig.savefig(str(out))
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Figure: Cost breakeven
# ---------------------------------------------------------------------------

def make_figure_cost_breakeven(results):
    """
    Plot Sharpe ratio vs. assumed one-way transaction cost (bps).
    Identifies the OLS/Kalman crossover point.
    """
    # Compute gross daily returns for OLS and Kalman
    def get_gross_returns(results, branch_key):
        """Reconstruct pre-cost daily returns from stored metrics."""
        result = results[branch_key]
        parts = []
        for fold in result.fold_results:
            dr = fold.metrics.daily_returns
            if dr is not None and len(dr) > 0:
                parts.append(dr)
        if not parts:
            return None
        return pd.concat(parts).sort_index()

    def sharpe_at_cost(returns, cost_bps, n_trades, n_days):
        """Approximate net-of-cost Sharpe by subtracting cost drag from daily returns."""
        if returns is None or len(returns) == 0:
            return np.nan
        # Cost drag per day: (cost_bps/10000 * 28/4 * n_trades / n_days)
        # 28bps round-trip = 4x one-way cost; divide by n_days to get per-day drag
        # cost_bps is one-way per leg; 28bps = 4 * 7bps round-trip
        daily_drag = (cost_bps / 10000) * 4 * n_trades / n_days
        adj_returns = returns - daily_drag
        std = adj_returns.std(ddof=1)
        if std == 0:
            return np.nan
        return adj_returns.mean() / std * np.sqrt(252)

    # Get trade counts
    def get_trade_count(results, branch_key):
        return sum(fold.metrics.n_trades for fold in results[branch_key].fold_results)

    costs = np.linspace(0, 15, 61)  # 0 to 15 bps one-way

    # All six main branches (A-F); G is appendix-only
    branch_order = ["ols", "kalman", "kalman_hmm", "ols_capped", "kalman_adaptive", "kalman_vgate"]
    branch_data = {}
    for branch in branch_order:
        if branch not in results:
            continue
        ret = get_gross_returns(results, branch)
        if ret is None:
            continue
        n_d = len(ret)
        n_t = get_trade_count(results, branch)
        branch_data[branch] = {
            "sharpes": [sharpe_at_cost(ret, c, n_t, n_d) for c in costs],
            "actual_cost_sharpe": sharpe_at_cost(ret, 7, n_t, n_d),
        }

    if "ols" not in branch_data or "kalman" not in branch_data:
        print("Warning: could not build cost breakeven figure")
        return None

    # Find OLS–Kalman crossover
    ols_s = np.array(branch_data["ols"]["sharpes"])
    kal_s = np.array(branch_data["kalman"]["sharpes"])
    diffs = ols_s - kal_s
    crossover = None
    for i in range(len(diffs)-1):
        if np.isfinite(diffs[i]) and np.isfinite(diffs[i+1]):
            if diffs[i] * diffs[i+1] <= 0:
                crossover = costs[i]
                break

    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    for branch in branch_order:
        if branch not in branch_data:
            continue
        ax.plot(costs, branch_data[branch]["sharpes"],
                color=COLOURS[branch],
                dashes=DASHES[branch],
                linewidth=1.3 if branch in ("ols", "kalman") else 0.9,
                label=LABELS[branch],
                alpha=1.0 if branch in ("ols", "kalman") else 0.7)
        # Dot at actual 7 bps
        ax.scatter([7], [branch_data[branch]["actual_cost_sharpe"]],
                   color=COLOURS[branch], s=20, zorder=5)

    ax.axhline(0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.axvline(7, color="grey", linewidth=0.8, linestyle=":", alpha=0.7,
               label="7 bps benchmark")

    if crossover is not None:
        ax.axvspan(crossover - 0.5, crossover + 0.5, color="#fbbf24", alpha=0.2,
                   label=f"Crossover zone ({crossover:.0f}–{crossover+1:.0f} bps)")

    ax.set_xlabel("One-Way Cost per Leg (bps)")
    ax.set_ylabel("Net-of-Cost Annualised Sharpe")
    ax.set_title("Cost Breakeven Analysis — All Six Branches (A–F)", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    fig.tight_layout()
    out = FIGURES_DIR / "figure_cost_breakeven.pdf"
    fig.savefig(str(out))
    plt.close(fig)
    print(f"Saved: {out}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import matplotlib.dates

    print("Loading walk-forward results...")
    with open(RESULTS_PKL, "rb") as f:
        results = pickle.load(f)
    print(f"Branches loaded: {list(results.keys())}")

    print("\nLoading Table 3...")
    if TABLE3_CSV.exists():
        table3 = pd.read_csv(TABLE3_CSV)
        print(f"Table 3 columns: {table3.columns.tolist()}")
        print(table3.head())
    else:
        table3 = pd.DataFrame()
        print("Warning: Table 3 CSV not found, skipping Figure 3")

    print("\nGenerating figures...")
    make_figure1(results)
    make_figure1b(results)
    make_figure2(results)
    if not table3.empty:
        make_figure3(table3)
    make_figure_cost_breakeven(results)

    print("\nAll figures regenerated successfully.")
    print(f"Output directory: {FIGURES_DIR}")
