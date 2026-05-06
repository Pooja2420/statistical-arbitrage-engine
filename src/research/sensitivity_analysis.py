"""
Kalman filter δ sensitivity analysis — Appendix B of the QME 2026 paper.

Motivation
----------
The Kalman process-noise scalar δ controls how quickly the hedge ratio
β_t is allowed to drift:
    Q = δ / (1 − δ)

A small δ (e.g. 1e-5) produces a slow-adapting, smoother β_t that
resembles OLS for long windows.  A large δ (e.g. 1e-3) produces rapid
adaptation that may over-fit to noise.  The default δ = 1e-4 is a
common practitioner choice.

We test three values:
    δ ∈ { 1e-5 (slow),  1e-4 (default),  1e-3 (fast) }

For each δ, we run the full walk-forward Kalman branch and record the
pooled Sharpe, MaxDD, trade count, and bootstrap CI.  This demonstrates
that the main results are not knife-edge at δ = 1e-4.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtesting.engine import BacktestConfig
from src.research.walk_forward import WalkForwardCV, WalkForwardResult
from src.research.results_tables import build_table1
from src.risk.risk_manager import bootstrap_sharpe_ci

logger = logging.getLogger(__name__)

# Default δ grid
DELTA_GRID: List[float] = [1e-5, 1e-4, 1e-3]
DELTA_LABELS: Dict[float, str] = {
    1e-5: "δ=1e-5 (slow)",
    1e-4: "δ=1e-4 (default)",
    1e-3: "δ=1e-3 (fast)",
}


def run_delta_sensitivity(
    prices: pd.DataFrame,
    delta_grid: Optional[List[float]] = None,
    train_days: int = 252,
    test_days: int = 126,
    step_days: int = 63,
    top_k_pairs: int = 10,
    backtest_config: Optional[BacktestConfig] = None,
    n_bootstrap: int = 1000,
    entry_z: float = 2.0,
) -> Dict[str, object]:
    """
    Run the Kalman walk-forward for each δ in the grid.

    Parameters
    ----------
    prices : pd.DataFrame
        Full price history.
    delta_grid : list of float, optional
        δ values to test (default: [1e-5, 1e-4, 1e-3]).
    n_bootstrap : int
        Bootstrap resamples for Sharpe CI.

    Returns
    -------
    dict with keys:
        'results'  — {label: WalkForwardResult} for each δ
        'table'    — pd.DataFrame with one row per δ (Sharpe, CI, MaxDD, trades)
    """
    if delta_grid is None:
        delta_grid = DELTA_GRID

    if backtest_config is None:
        backtest_config = BacktestConfig()

    all_results: Dict[str, WalkForwardResult] = {}

    for delta in delta_grid:
        label = DELTA_LABELS.get(delta, f"δ={delta:.0e}")
        logger.info("Sensitivity run: %s", label)

        wf = WalkForwardCV(
            train_days=train_days,
            test_days=test_days,
            step_days=step_days,
            top_k_pairs=top_k_pairs,
            kalman_delta=delta,
            entry_z=entry_z,
            backtest_config=backtest_config,
        )
        result = wf.run_branch(prices, branch="kalman")
        # Tag the result with its delta label for table generation
        result.branch = label
        all_results[label] = result

    table = _build_sensitivity_table(all_results, n_bootstrap=n_bootstrap)
    return {"results": all_results, "table": table}


def _build_sensitivity_table(
    results: Dict[str, WalkForwardResult],
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """
    Build Appendix B table: one row per δ value.

    Columns: δ Label | Ann. Return % | Sharpe | Sharpe CI 95% |
             Sortino | Max DD % | N Trades | Mean Pairs/Fold
    """
    from src.risk.risk_manager import RiskAnalytics

    rows = []
    for label, result in results.items():
        pooled = result.pooled_daily_returns
        if len(pooled) < 10:
            continue

        ra = RiskAnalytics(pooled)
        boot = bootstrap_sharpe_ci(pooled, n_bootstrap=n_bootstrap)

        all_trades = [
            t for fold in result.fold_results
            for t in fold.metrics.trades
            if t.exit_date is not None
        ]

        rows.append({
            "δ Setting": label,
            "Ann. Return (%)": round(ra.annualised_return() * 100, 2),
            "Sharpe": round(boot.point_estimate, 3),
            "Sharpe 95% CI": f"[{boot.ci_lower:.3f}, {boot.ci_upper:.3f}]",
            "Sortino": round(ra.sortino_ratio(), 3),
            "Max Drawdown (%)": round(ra.max_drawdown() * 100, 2),
            "N Trades (pooled)": len(all_trades),
            "N Folds": result.n_folds,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Enhancement A: Cost-Breakeven Analysis
# ---------------------------------------------------------------------------

# Default one-way cost assumed in backtests (bps)
_BASELINE_COST_ONE_WAY_BPS: float = 7.0   # 5 bps commission + 2 bps slippage


def compute_sharpe_vs_cost(
    results: Dict[str, "WalkForwardResult"],
    cost_grid_bps: Optional[List[float]] = None,
    n_bootstrap: int = 500,
) -> pd.DataFrame:
    """
    Compute approximate annualised Sharpe ratio for each branch at a range of
    one-way transaction cost levels.

    Method
    ------
    The original backtest ran at a fixed one-way cost c0 (default 7 bps = 5 bps
    commission + 2 bps slippage).  For a new hypothetical one-way cost c, the
    daily P&L is adjusted as:

        adj_return_t = original_return_t
                       + (c0 - c) * 2 / 10000 * trades_per_day_t

    where ``trades_per_day_t`` is the count of round-trip trades executed on day t.
    Since per-day trade counts are not stored, we approximate using aggregate stats:

        total_cost_diff = (c - c0) * 2 / 10000 * N_trades * notional_per_trade_avg
        adjusted_total_return = original_total_return * capital - total_cost_diff

    This is an aggregate approximation sufficient for the figure.  The Sharpe is
    then recomputed on the adjusted daily return series by scaling the mean return:

        adj_daily_mean = original_daily_mean + (c0 - c) * 2 / 10000 * trades_per_day_avg
        Sharpe_adj = adj_daily_mean / daily_std * sqrt(252)

    Parameters
    ----------
    results : dict  {branch_name: WalkForwardResult}
    cost_grid_bps : list of float
        One-way costs in basis points to evaluate
        (default [0, 1, 2, 3, 5, 7, 10, 15]).
    n_bootstrap : int
        Unused here (reserved for future bootstrap CI extension).

    Returns
    -------
    pd.DataFrame
        Rows = branches, columns = cost levels (bps), values = Sharpe ratios.
    """
    from src.risk.risk_manager import RiskAnalytics

    if cost_grid_bps is None:
        cost_grid_bps = [0, 1, 2, 3, 5, 7, 10, 15]

    c0 = _BASELINE_COST_ONE_WAY_BPS / 10000.0  # convert to fraction

    rows = {}
    for branch, result in results.items():
        pooled_returns = result.pooled_daily_returns
        if len(pooled_returns) < 10:
            continue

        # Aggregate statistics from pooled OOS returns
        n_trading_days = len(pooled_returns)
        daily_std = float(pooled_returns.std())
        if daily_std == 0:
            continue

        # Total completed trades across all folds
        n_trades_total = result.total_trades

        # Average number of round-trips per trading day
        trades_per_day_avg = n_trades_total / max(n_trading_days, 1)

        # Original daily mean return
        original_daily_mean = float(pooled_returns.mean())

        sharpe_per_cost = {}
        for cost_bps in cost_grid_bps:
            c_new = cost_bps / 10000.0
            # Adjustment to daily mean from cost change (round-trip = 2x one-way)
            cost_adj_per_day = (c0 - c_new) * 2 * trades_per_day_avg
            adj_daily_mean = original_daily_mean + cost_adj_per_day
            sharpe_adj = adj_daily_mean / daily_std * np.sqrt(252)
            sharpe_per_cost[cost_bps] = round(sharpe_adj, 4)

        rows[branch] = sharpe_per_cost

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).T
    df.index.name = "branch"
    df.columns.name = "one_way_cost_bps"
    return df


def compute_breakeven_cost(
    results: Dict[str, "WalkForwardResult"],
    base_branch: str = "ols",
    cost_grid_bps: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute the one-way transaction cost (bps) at which each branch's Sharpe
    equals the OLS (base_branch) Sharpe at that same cost level.

    This is the crossover point: below this cost, the branch outperforms OLS;
    above this cost, OLS is preferred.

    Parameters
    ----------
    results : dict  {branch_name: WalkForwardResult}
    base_branch : str
        Reference branch to compare against (default "ols").
    cost_grid_bps : list of float, optional
        Cost grid to evaluate (default: very fine grid 0–20 bps).

    Returns
    -------
    dict  {branch: breakeven_cost_bps}
        NaN if no crossover is found within the grid.
    """
    if cost_grid_bps is None:
        # Fine grid for accurate interpolation
        cost_grid_bps = list(np.arange(0, 21, 0.5))

    sharpe_table = compute_sharpe_vs_cost(results, cost_grid_bps=cost_grid_bps)

    if sharpe_table.empty or base_branch not in sharpe_table.index:
        logger.warning("Cannot compute breakeven cost: base branch '%s' missing.", base_branch)
        return {}

    ols_row = sharpe_table.loc[base_branch]
    breakeven = {}

    for branch in sharpe_table.index:
        if branch == base_branch:
            continue
        branch_row = sharpe_table.loc[branch]
        # Find the cost where branch_sharpe == ols_sharpe (linear interpolation)
        diff = branch_row - ols_row
        # Look for sign change (crossover from negative to positive diff)
        costs = np.array([float(c) for c in diff.index])
        diffs = diff.values.astype(float)

        crossover_cost = float("nan")
        for i in range(len(diffs) - 1):
            if diffs[i] <= 0 and diffs[i + 1] > 0:
                # Linear interpolation of zero-crossing
                t = -diffs[i] / (diffs[i + 1] - diffs[i])
                crossover_cost = costs[i] + t * (costs[i + 1] - costs[i])
                break
            elif diffs[i] >= 0 and diffs[i + 1] < 0:
                # Branch is always worse above this point
                t = diffs[i] / (diffs[i] - diffs[i + 1])
                crossover_cost = costs[i] + t * (costs[i + 1] - costs[i])
                break

        breakeven[branch] = round(crossover_cost, 2)
        if not np.isnan(crossover_cost):
            logger.info(
                "Breakeven cost for branch '%s' vs '%s': %.2f bps (one-way)",
                branch, base_branch, crossover_cost,
            )
        else:
            logger.info(
                "No breakeven crossover found for branch '%s' vs '%s' within [0, 20] bps.",
                branch, base_branch,
            )

    return breakeven


def save_sensitivity_table(
    sensitivity_output: dict,
    output_dir: str = "results/tables",
) -> str:
    """Save the sensitivity table to CSV and return the file path."""
    from pathlib import Path
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    table = sensitivity_output.get("table", pd.DataFrame())
    path = str(out / "appendix_b_delta_sensitivity.csv")
    table.to_csv(path, index=False)
    logger.info("Saved δ sensitivity table → %s", path)
    return path


def plot_sensitivity_sharpe(sensitivity_output: dict) -> "go.Figure":
    """
    Bar chart comparing Sharpe ratios across δ values with CI error bars.
    Used in Appendix B of the paper.
    """
    import plotly.graph_objects as go

    table = sensitivity_output.get("table", pd.DataFrame())
    if table.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
        return fig

    results = sensitivity_output.get("results", {})

    labels, sharpes, ci_lowers, ci_uppers = [], [], [], []
    for label, result in results.items():
        pooled = result.pooled_daily_returns
        if len(pooled) < 10:
            continue
        boot = bootstrap_sharpe_ci(pooled, n_bootstrap=500)
        labels.append(label)
        sharpes.append(boot.point_estimate)
        ci_lowers.append(boot.point_estimate - boot.ci_lower)
        ci_uppers.append(boot.ci_upper - boot.point_estimate)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels,
        y=sharpes,
        error_y=dict(
            type="data",
            symmetric=False,
            array=ci_uppers,
            arrayminus=ci_lowers,
            visible=True,
            color="#6b7280",
            thickness=2,
            width=6,
        ),
        marker_color=["#6b7280", "#2563eb", "#7c3aed"],
        text=[f"{s:.3f}" for s in sharpes],
        textposition="outside",
        name="Sharpe Ratio",
    ))

    # Highlight default
    default_label = DELTA_LABELS.get(1e-4, "δ=1e-4 (default)")
    if default_label in labels:
        idx = labels.index(default_label)
        fig.add_annotation(
            x=default_label, y=sharpes[idx] + ci_uppers[idx] + 0.15,
            text="★ default", showarrow=False,
            font=dict(size=10, color="#2563eb"),
        )

    fig.update_layout(
        title="Appendix B — Kalman δ Sensitivity: Annualised Sharpe Ratio",
        xaxis_title="δ Setting",
        yaxis_title="Annualised Sharpe Ratio",
        template="plotly_white",
        height=400,
        margin=dict(l=60, r=20, t=60, b=60),
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey", opacity=0.4)
    return fig
