"""
Table generators for the QME 2026 paper.

Produces publication-ready DataFrames from WalkForwardResult objects.

Tables
------
Table 1  — H1: OLS vs Kalman pooled OOS performance
           Sharpe, Sortino, CAGR, MaxDD, Win Rate, N Trades
           + bootstrap 95% CI on Sharpe, Wilcoxon p-value

Table 2  — Fold-by-fold Sharpe breakdown (both branches)
           Useful for showing consistency across regimes

Table 3  — β-drift quartile subgroup analysis
           Sharpe improvement (Kalman − OLS) by drift-rate quartile
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.research.walk_forward import WalkForwardResult, WalkForwardCV
from src.risk.risk_manager import bootstrap_sharpe_ci, bootstrap_sharpe_comparison


# ---------------------------------------------------------------------------
# Table 1: pooled OOS comparison (H1)
# ---------------------------------------------------------------------------


def build_table1(
    results: Dict[str, WalkForwardResult],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Build Table 1: pooled OOS performance for each branch.

    For each branch, aggregates daily returns across all OOS folds and
    computes point-estimate metrics + BCa bootstrap CI on Sharpe.

    Parameters
    ----------
    results : dict  {branch_name: WalkForwardResult}
    n_bootstrap : int
    confidence : float

    Returns
    -------
    pd.DataFrame
        One row per branch. Columns:
        Branch | Ann. Return % | Volatility % | Sharpe | Sharpe CI Lower |
        Sharpe CI Upper | Sortino | Max Drawdown % | Win Rate % | N Trades |
        N Folds | Mean Pairs/Fold
    """
    from src.risk.risk_manager import RiskAnalytics

    rows = []
    for branch, result in results.items():
        pooled_returns = result.pooled_daily_returns
        if len(pooled_returns) < 10:
            continue

        ra = RiskAnalytics(pooled_returns)
        boot = bootstrap_sharpe_ci(pooled_returns, confidence=confidence, n_bootstrap=n_bootstrap)

        # Win rate from pooled trades
        all_trades = []
        for fold in result.fold_results:
            all_trades.extend([t for t in fold.metrics.trades if t.exit_date is not None])
        win_rate = (sum(1 for t in all_trades if t.pnl > 0) / len(all_trades)) if all_trades else 0.0

        mean_pairs = np.mean([f.n_pairs_selected for f in result.fold_results])

        rows.append({
            "Branch": branch.upper().replace("_", "+"),
            "Ann. Return (%)": round(ra.annualised_return() * 100, 2),
            "Volatility (%)": round(ra.annualised_volatility() * 100, 2),
            "Sharpe": round(boot.point_estimate, 3),
            f"Sharpe CI Lower ({int(confidence*100)}%)": round(boot.ci_lower, 3),
            f"Sharpe CI Upper ({int(confidence*100)}%)": round(boot.ci_upper, 3),
            "Sortino": round(ra.sortino_ratio(), 3),
            "Max Drawdown (%)": round(ra.max_drawdown() * 100, 2),
            "Win Rate (%)": round(win_rate * 100, 1),
            "N Trades (pooled)": len(all_trades),
            "N Folds": result.n_folds,
            "Mean Pairs/Fold": round(mean_pairs, 1),
        })

    df = pd.DataFrame(rows)
    return df


def build_table1_with_pvalue(
    results: Dict[str, WalkForwardResult],
    base_branch: str = "ols",
    test_branch: str = "kalman",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> tuple:
    """
    Build Table 1 plus H1 hypothesis test results.

    Returns (table1_df, comparison_dict) where comparison_dict contains
    Wilcoxon p-value and bootstrap Sharpe comparison stats.
    """
    table1 = build_table1(results, n_bootstrap=n_bootstrap, confidence=confidence)

    comparison = {}
    if base_branch in results and test_branch in results:
        # Wilcoxon on fold-level Sharpes
        wf_comparison = WalkForwardCV.compare_branches(
            results[base_branch], results[test_branch]
        )
        # Bootstrap on pooled daily returns
        boot_comparison = bootstrap_sharpe_comparison(
            results[base_branch].pooled_daily_returns,
            results[test_branch].pooled_daily_returns,
            confidence=confidence,
            n_bootstrap=n_bootstrap,
        )
        comparison = {**wf_comparison, **{f"boot_{k}": v for k, v in boot_comparison.items()}}

    return table1, comparison


# ---------------------------------------------------------------------------
# Table 2: fold-by-fold Sharpe breakdown
# ---------------------------------------------------------------------------


def build_table2(
    results: Dict[str, WalkForwardResult],
) -> pd.DataFrame:
    """
    Build Table 2: fold-by-fold performance for each branch.

    Shows consistency across regimes — a key diagnostic for the paper.

    Returns
    -------
    pd.DataFrame with MultiIndex columns (branch, metric) or a flat wide table.
    """
    fold_data = {}

    for branch, result in results.items():
        branch_rows = []
        for fold in result.fold_results:
            branch_rows.append({
                "fold": fold.fold_idx,
                "test_period": f"{fold.test_start.strftime('%b %Y')}–{fold.test_end.strftime('%b %Y')}",
                "n_pairs": fold.n_pairs_selected,
                "n_trades": fold.metrics.n_trades,
                "sharpe": round(fold.metrics.sharpe_ratio, 3),
                "max_dd_pct": round(fold.metrics.max_drawdown * 100, 2),
                "ann_return_pct": round(fold.metrics.annualised_return * 100, 2),
            })
        fold_data[branch] = pd.DataFrame(branch_rows).set_index("fold")

    if not fold_data:
        return pd.DataFrame()

    # Wide format: one row per fold, columns grouped by branch
    branches = list(fold_data.keys())
    base = fold_data[branches[0]][["test_period"]].copy()

    for branch in branches:
        df_b = fold_data[branch]
        label = branch.upper().replace("_", "+")
        for col in ["n_pairs", "n_trades", "sharpe", "max_dd_pct", "ann_return_pct"]:
            if col in df_b.columns:
                base[f"{label}_{col}"] = df_b[col]

    # Add Sharpe delta column if both OLS and Kalman present
    if "ols" in fold_data and "kalman" in fold_data:
        ols_sharpe = fold_data["ols"]["sharpe"]
        kal_sharpe = fold_data["kalman"]["sharpe"]
        base["Sharpe_Delta (Kalman−OLS)"] = (kal_sharpe - ols_sharpe).round(3)

    base.reset_index(inplace=True)
    return base


# ---------------------------------------------------------------------------
# Table 3: β-drift quartile subgroup analysis
# ---------------------------------------------------------------------------


def build_table3_beta_drift(
    results: Dict[str, WalkForwardResult],
    ols_branch: str = "ols",
    kalman_branch: str = "kalman",
) -> pd.DataFrame:
    """
    Build Table 3: Sharpe improvement (Kalman − OLS) by β-drift quartile.

    β-drift rate = std(Δβ_t) / mean(|β_t|) per month for each pair-fold.
    Pairs in the top quartile (fastest-drifting) should show the largest
    improvement from dynamic hedge ratio estimation.

    This is the key conditional result: adaptive estimation is warranted
    only when co-movement drifts rapidly.

    Returns
    -------
    pd.DataFrame with columns: quartile, drift_rate_range, n_pairs,
    mean_sharpe_ols, mean_sharpe_kalman, mean_sharpe_improvement
    """
    if kalman_branch not in results:
        return pd.DataFrame(columns=["quartile", "drift_rate_range", "n_pairs",
                                      "mean_sharpe_ols", "mean_sharpe_kalman",
                                      "mean_sharpe_improvement"])

    kal_result = results[kalman_branch]

    # Collect (pair, fold, drift_rate, kal_sharpe) — pair-level data
    # Note: we have portfolio-level Sharpe per fold, not per-pair Sharpe.
    # As a proxy: use fold-level portfolio Sharpe with the mean drift rate of
    # all pairs in that fold. For paper, note this is a fold-level analysis.
    drift_rows = []
    for fold in kal_result.fold_results:
        if not fold.beta_drift_rates:
            continue
        mean_drift = float(np.mean(list(fold.beta_drift_rates.values())))
        kal_sharpe = fold.metrics.sharpe_ratio
        ols_sharpe = None

        # Look up matching OLS fold
        if ols_branch in results:
            ols_folds = results[ols_branch].fold_results
            matching = [f for f in ols_folds if f.fold_idx == fold.fold_idx]
            if matching:
                ols_sharpe = matching[0].metrics.sharpe_ratio

        drift_rows.append({
            "fold_idx": fold.fold_idx,
            "mean_drift_rate": mean_drift,
            "kal_sharpe": kal_sharpe,
            "ols_sharpe": ols_sharpe if ols_sharpe is not None else np.nan,
            "sharpe_improvement": kal_sharpe - ols_sharpe if ols_sharpe is not None else np.nan,
        })

    if not drift_rows:
        return pd.DataFrame()

    df = pd.DataFrame(drift_rows)
    df = df.dropna(subset=["sharpe_improvement"])

    if len(df) < 4:
        return df

    # Assign quartiles by drift rate
    df["drift_quartile"] = pd.qcut(
        df["mean_drift_rate"], q=4,
        labels=["Q1 (slow)", "Q2", "Q3", "Q4 (fast)"],
        duplicates="drop",
    )

    summary = df.groupby("drift_quartile", observed=True).agg(
        n_folds=("fold_idx", "count"),
        drift_rate_min=("mean_drift_rate", "min"),
        drift_rate_max=("mean_drift_rate", "max"),
        mean_sharpe_ols=("ols_sharpe", "mean"),
        mean_sharpe_kalman=("kal_sharpe", "mean"),
        mean_sharpe_improvement=("sharpe_improvement", "mean"),
    ).reset_index()

    summary["drift_rate_range"] = summary.apply(
        lambda r: f"{r['drift_rate_min']:.4f}–{r['drift_rate_max']:.4f}", axis=1
    )
    summary["mean_sharpe_ols"] = summary["mean_sharpe_ols"].round(3)
    summary["mean_sharpe_kalman"] = summary["mean_sharpe_kalman"].round(3)
    summary["mean_sharpe_improvement"] = summary["mean_sharpe_improvement"].round(3)

    return summary[[
        "drift_quartile", "drift_rate_range", "n_folds",
        "mean_sharpe_ols", "mean_sharpe_kalman", "mean_sharpe_improvement",
    ]].rename(columns={"drift_quartile": "Quartile",
                        "drift_rate_range": "Drift Rate Range (monthly)",
                        "n_folds": "N Folds",
                        "mean_sharpe_ols": "Mean Sharpe (OLS)",
                        "mean_sharpe_kalman": "Mean Sharpe (Kalman)",
                        "mean_sharpe_improvement": "Sharpe Improvement"})


# ---------------------------------------------------------------------------
# Enhancement C: Regime-Conditional Performance Table
# ---------------------------------------------------------------------------

# Macroeconomic regime date boundaries (based on test_start of each fold)
_REGIME_BOUNDARIES = [
    ("COVID shock",      None,                    pd.Timestamp("2021-07-01")),
    ("QE recovery",      pd.Timestamp("2021-07-01"), pd.Timestamp("2022-03-01")),
    ("Rate hike cycle",  pd.Timestamp("2022-03-01"), pd.Timestamp("2023-07-01")),
    ("AI concentration", pd.Timestamp("2023-07-01"), None),
]


def _assign_regime(test_start: pd.Timestamp) -> str:
    """Return the macroeconomic regime name for a given fold test_start date."""
    for name, start, end in _REGIME_BOUNDARIES:
        if (start is None or test_start >= start) and (end is None or test_start < end):
            return name
    return "Unknown"


def build_regime_table(
    results: Dict[str, WalkForwardResult],
) -> pd.DataFrame:
    """
    Build a regime-conditional performance table (Enhancement C).

    Assigns each walk-forward fold to one of four macroeconomic regimes based
    on the fold's ``test_start`` date, then computes mean Sharpe, mean MaxDD,
    and total trade count for each regime × branch combination.

    Regime Definitions
    ------------------
    - COVID shock:      test_start < 2021-07-01
    - QE recovery:      2021-07-01 ≤ test_start < 2022-03-01
    - Rate hike cycle:  2022-03-01 ≤ test_start < 2023-07-01
    - AI concentration: test_start ≥ 2023-07-01

    Parameters
    ----------
    results : dict  {branch_name: WalkForwardResult}

    Returns
    -------
    pd.DataFrame
        Wide format with regime as rows and (branch, metric) as columns.
        Metrics per cell: mean_sharpe, mean_mdd_pct, n_trades, n_folds.
    """
    regime_order = [name for name, _, _ in _REGIME_BOUNDARIES]

    # Collect per-fold data across all branches
    all_rows = []
    for branch, result in results.items():
        for fold in result.fold_results:
            regime = _assign_regime(fold.test_start)
            all_rows.append({
                "branch": branch,
                "regime": regime,
                "fold_idx": fold.fold_idx,
                "sharpe": fold.metrics.sharpe_ratio,
                "max_dd_pct": fold.metrics.max_drawdown * 100,
                "n_trades": fold.metrics.n_trades,
            })

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    # Aggregate per regime × branch
    agg = (
        df.groupby(["regime", "branch"])
        .agg(
            mean_sharpe=("sharpe", "mean"),
            mean_mdd_pct=("max_dd_pct", "mean"),
            n_trades=("n_trades", "sum"),
            n_folds=("fold_idx", "count"),
        )
        .reset_index()
    )
    agg["mean_sharpe"] = agg["mean_sharpe"].round(3)
    agg["mean_mdd_pct"] = agg["mean_mdd_pct"].round(2)

    # Pivot to wide format: rows=regime, columns=branch×metric
    wide = agg.pivot(index="regime", columns="branch")
    wide = wide.reindex(regime_order)  # enforce chronological regime order
    wide.index.name = "Regime"

    # Flatten column MultiIndex for readability
    wide.columns = [f"{branch}_{metric}" for metric, branch in wide.columns]
    wide = wide.reset_index()

    return wide


def build_regime_table_long(
    results: Dict[str, WalkForwardResult],
) -> pd.DataFrame:
    """
    Alternative long-format regime table for paper inclusion.

    Returns a DataFrame with one row per (regime, branch) with columns:
    Regime | Branch | N Folds | Mean Sharpe | Mean MaxDD (%) | N Trades (total)

    This is more suitable for direct LaTeX formatting.
    """
    regime_order = [name for name, _, _ in _REGIME_BOUNDARIES]
    # Human-readable branch labels
    branch_labels = {
        "ols":              "OLS (A)",
        "kalman":           "Kalman (B)",
        "kalman_hmm":       "Kalman+HMM (C)",
        "ols_capped":       "OLS-cap (D)",
        "kalman_adaptive":  "Adaptive-δ (E)",
        "kalman_vgate":     "VGate (F)",
    }

    all_rows = []
    for branch, result in results.items():
        for fold in result.fold_results:
            regime = _assign_regime(fold.test_start)
            all_rows.append({
                "branch": branch,
                "regime": regime,
                "sharpe": fold.metrics.sharpe_ratio,
                "max_dd_pct": fold.metrics.max_drawdown * 100,
                "n_trades": fold.metrics.n_trades,
            })

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    agg = (
        df.groupby(["regime", "branch"])
        .agg(
            n_folds=("sharpe", "count"),
            mean_sharpe=("sharpe", "mean"),
            mean_mdd_pct=("max_dd_pct", "mean"),
            n_trades=("n_trades", "sum"),
        )
        .reset_index()
    )
    agg["mean_sharpe"] = agg["mean_sharpe"].round(3)
    agg["mean_mdd_pct"] = agg["mean_mdd_pct"].round(2)
    agg["branch_label"] = agg["branch"].map(lambda b: branch_labels.get(b, b.upper()))

    # Sort by regime chronological order, then branch
    agg["regime_order"] = agg["regime"].map(
        {r: i for i, r in enumerate(regime_order)}
    ).fillna(99)
    agg = agg.sort_values(["regime_order", "branch"]).drop(columns="regime_order")

    return agg[["regime", "branch_label", "n_folds", "mean_sharpe", "mean_mdd_pct", "n_trades"]].rename(
        columns={
            "regime": "Regime",
            "branch_label": "Branch",
            "n_folds": "N Folds",
            "mean_sharpe": "Mean Sharpe",
            "mean_mdd_pct": "Mean MaxDD (%)",
            "n_trades": "N Trades",
        }
    )


# ---------------------------------------------------------------------------
# Save tables to CSV
# ---------------------------------------------------------------------------


def save_tables(
    results: Dict[str, WalkForwardResult],
    output_dir: str = "results/tables",
    n_bootstrap: int = 1000,
) -> Dict[str, str]:
    """
    Generate and save all tables to CSV files.

    Returns
    -------
    dict mapping table name → file path
    """
    from pathlib import Path
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved = {}

    t1, comparison = build_table1_with_pvalue(results, n_bootstrap=n_bootstrap)
    p1 = str(out / "table1_ols_vs_kalman.csv")
    t1.to_csv(p1, index=False)
    saved["table1"] = p1

    # Save comparison stats as a single-row CSV
    if comparison:
        comp_df = pd.DataFrame([comparison])
        p_comp = str(out / "table1_h1_comparison_stats.csv")
        comp_df.to_csv(p_comp, index=False)
        saved["h1_comparison"] = p_comp

    t2 = build_table2(results)
    p2 = str(out / "table2_fold_by_fold.csv")
    t2.to_csv(p2, index=False)
    saved["table2"] = p2

    t3 = build_table3_beta_drift(results)
    if not t3.empty:
        p3 = str(out / "table3_beta_drift_quartile.csv")
        t3.to_csv(p3, index=False)
        saved["table3"] = p3

    # Regime-conditional performance tables
    t_regime = build_regime_table(results)
    if not t_regime.empty:
        p_regime = str(out / "table4_regime_performance.csv")
        t_regime.to_csv(p_regime, index=False)
        saved["table4_regime"] = p_regime

    t_regime_long = build_regime_table_long(results)
    if not t_regime_long.empty:
        p_regime_long = str(out / "table4_regime_performance_long.csv")
        t_regime_long.to_csv(p_regime_long, index=False)
        saved["table4_regime_long"] = p_regime_long

    return saved
