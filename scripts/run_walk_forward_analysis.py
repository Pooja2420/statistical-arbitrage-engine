"""
Run the full OLS vs Kalman walk-forward analysis for the QME 2026 paper.

Usage
-----
    python scripts/run_walk_forward_analysis.py

Output
------
    results/tables/table1_ols_vs_kalman.csv
    results/tables/table1_h1_comparison_stats.csv
    results/tables/table2_fold_by_fold.csv
    results/tables/table3_beta_drift_quartile.csv
    results/figures/figure1_equity_curves.html
    results/figures/figure1b_drawdown.html
    results/figures/figure2_bootstrap_sharpe.html
    results/figures/figure3_beta_drift.html
    results/walk_forward_results.pkl          (serialised results for reuse)

Runtime estimate
----------------
  ~2–4 hours on a laptop (CPU only).
  The walk-forward runs PairScanner on each fold's train window (~14 folds × ~1225 pairs).
  Progress is logged to console at each fold.

  To run a quick smoke-test on synthetic data first:
    python scripts/run_walk_forward_analysis.py --synthetic
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtesting.engine import BacktestConfig
from src.data.data_loader import DataLoader
from src.research.walk_forward import WalkForwardCV
from src.research.results_tables import save_tables, build_table3_beta_drift
from src.research.paper_figures import save_figures
from src.research.survivorship_bias import SurvivorshipBiasAudit
from src.research.sensitivity_analysis import run_delta_sensitivity, save_sensitivity_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WALK_FORWARD_CONFIG = dict(
    train_days=252,
    test_days=126,
    step_days=63,
    top_k_pairs=10,
    kalman_delta=1e-4,
    entry_z=2.0,
    exit_z=1.0,
    stop_z=4.0,
)

BACKTEST_CONFIG = BacktestConfig(
    initial_capital=1_000_000.0,
    position_size_pct=0.10,
    transaction_cost_bps=5.0,
    slippage_bps=2.0,
    stop_loss_pct=0.05,
    max_holding_days=45,
)

DATA_CONFIG = dict(
    start_date="2020-01-01",
    end_date="2024-12-31",
)

N_BOOTSTRAP = 1000
# All six branches: A (OLS), B (Kalman), C (Kalman+HMM),
# D (OLS-cap), E (Adaptive-δ), F (Kalman+VGate)
BRANCHES = ["ols", "kalman", "kalman_hmm", "ols_capped", "kalman_adaptive", "kalman_vgate"]


# ---------------------------------------------------------------------------
# Synthetic data (for smoke-test / CI)
# ---------------------------------------------------------------------------

def _make_synthetic_universe(n_days: int = 800, n_pairs: int = 4, seed: int = 0) -> pd.DataFrame:
    """
    Generate a synthetic price universe of cointegrated pairs for testing.
    Returns a DataFrame with 2*n_pairs tickers.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    tickers = {}
    betas = [1.1, 0.9, 1.3, 0.8][:n_pairs]
    for i in range(n_pairs):
        beta = betas[i]
        common = np.cumsum(rng.normal(0, 0.01, n_days))
        log_b = 5.0 + common + rng.normal(0, 0.004, n_days)
        log_a = 4.9 + beta * common + rng.normal(0, 0.004, n_days)
        tickers[f"A{i+1}"] = np.exp(log_a)
        tickers[f"B{i+1}"] = np.exp(log_b)
    return pd.DataFrame(tickers, index=dates)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(prices: pd.DataFrame, synthetic: bool = False) -> dict:
    """
    Execute the full walk-forward pipeline on the given price data.

    Returns dict with keys: results, tables_saved, figures_saved
    """
    logger.info("=" * 60)
    logger.info("QME 2026 PAPER — Walk-Forward Analysis")
    logger.info("Price data shape: %s  (%s → %s)",
                prices.shape, prices.index[0].date(), prices.index[-1].date())
    logger.info("=" * 60)

    # --- Survivorship bias audit ---
    logger.info("Running survivorship bias audit…")
    audit = SurvivorshipBiasAudit(**DATA_CONFIG)
    audit_result = audit.run(list(prices.columns))
    audit_result.print_report()

    # --- Walk-forward cross-validation ---
    wf = WalkForwardCV(**WALK_FORWARD_CONFIG, backtest_config=BACKTEST_CONFIG)
    folds = wf.get_fold_dates(prices.index)
    logger.info("Walk-forward design: %d folds  (train=%d, test=%d, step=%d days)",
                len(folds), WALK_FORWARD_CONFIG["train_days"],
                WALK_FORWARD_CONFIG["test_days"], WALK_FORWARD_CONFIG["step_days"])

    results = wf.run_all_branches(prices, branches=BRANCHES)

    # --- Print aggregate stats ---
    logger.info("\n%s", "=" * 60)
    logger.info("AGGREGATE RESULTS")
    logger.info("%s", "=" * 60)
    for branch, result in results.items():
        stats = result.aggregate_stats()
        logger.info(
            "[%s]  folds=%d  trades=%d  mean_Sharpe=%.3f±%.3f  mean_MaxDD=%.1f%%",
            branch.upper(), stats["n_folds"], stats["total_trades"],
            stats["mean_sharpe"], stats["std_sharpe"],
            stats["mean_max_drawdown"] * 100,
        )

    # --- H1 comparison: Kalman vs OLS ---
    if "ols" in results and "kalman" in results:
        comparison = WalkForwardCV.compare_branches(results["ols"], results["kalman"])
        logger.info(
            "\nH1 TEST (Kalman vs OLS):  Δ_Sharpe=%.3f  Wilcoxon p=%.4f  [%s]",
            comparison["mean_sharpe_delta"],
            comparison["wilcoxon_pvalue"],
            comparison["direction"],
        )

    # --- H2 comparison: Kalman+HMM vs Kalman ---
    if "kalman" in results and "kalman_hmm" in results:
        h2 = WalkForwardCV.compare_branches(results["kalman"], results["kalman_hmm"])
        kal_mdd = float(np.mean([f.metrics.max_drawdown for f in results["kalman"].fold_results]))
        hmm_mdd = float(np.mean([f.metrics.max_drawdown for f in results["kalman_hmm"].fold_results]))
        mdd_reduction = (kal_mdd - hmm_mdd) / abs(kal_mdd) * 100 if kal_mdd != 0 else 0
        kal_trades = results["kalman"].total_trades
        hmm_trades = results["kalman_hmm"].total_trades
        trade_freq_reduction = (kal_trades - hmm_trades) / max(kal_trades, 1) * 100
        logger.info(
            "\nH2 TEST (Kalman+HMM vs Kalman):  MaxDD reduction=%.1f%%  "
            "Trade freq reduction=%.1f%%  Δ_Sharpe=%.3f  Wilcoxon p=%.4f",
            mdd_reduction, trade_freq_reduction,
            h2["mean_sharpe_delta"], h2["wilcoxon_pvalue"],
        )

    # --- Save results object ---
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    pkl_path = results_dir / "walk_forward_results.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(results, f)
    logger.info("Saved WalkForwardResult objects → %s", pkl_path)

    # --- Generate and save tables ---
    logger.info("\nGenerating tables…")
    tables_saved = save_tables(results, output_dir="results/tables", n_bootstrap=N_BOOTSTRAP)
    for name, path in tables_saved.items():
        logger.info("  Saved %s → %s", name, path)

    # Print Table 1
    from src.research.results_tables import build_table1
    t1 = build_table1(results, n_bootstrap=N_BOOTSTRAP)
    logger.info("\nTABLE 1 — Pooled OOS Performance:\n%s", t1.to_string(index=False))

    # Print Table 2 (first 6 folds)
    from src.research.results_tables import build_table2
    t2 = build_table2(results)
    logger.info("\nTABLE 2 — Fold-by-Fold Sharpe:\n%s", t2.head(6).to_string(index=False))

    # Print Table 3
    t3 = build_table3_beta_drift(results)
    if not t3.empty:
        logger.info("\nTABLE 3 — β-Drift Quartile Subgroup:\n%s", t3.to_string(index=False))

    # --- Regime-conditional performance table ---
    logger.info("\nBuilding regime-conditional performance table…")
    from src.research.results_tables import build_regime_table_long
    regime_table = build_regime_table_long(results)
    if not regime_table.empty:
        logger.info("\nTABLE 4 — Regime-Conditional Performance:\n%s", regime_table.to_string(index=False))

    # --- Cost-breakeven analysis ---
    logger.info("\nComputing cost-breakeven analysis…")
    from src.research.sensitivity_analysis import compute_sharpe_vs_cost, compute_breakeven_cost
    cost_grid = [0, 1, 2, 3, 5, 7, 10, 15]
    sharpe_vs_cost = compute_sharpe_vs_cost(results, cost_grid_bps=cost_grid, n_bootstrap=500)
    breakeven = compute_breakeven_cost(results, base_branch="ols", cost_grid_bps=cost_grid)
    logger.info("\nSharpe vs cost:\n%s", sharpe_vs_cost.to_string())
    logger.info("\nBreakeven costs (bps): %s", breakeven)

    # --- δ sensitivity analysis ---
    logger.info("\nRunning Kalman δ sensitivity analysis…")
    sensitivity_output = run_delta_sensitivity(
        prices,
        train_days=WALK_FORWARD_CONFIG["train_days"],
        test_days=WALK_FORWARD_CONFIG["test_days"],
        step_days=WALK_FORWARD_CONFIG["step_days"],
        top_k_pairs=WALK_FORWARD_CONFIG["top_k_pairs"],
        backtest_config=BACKTEST_CONFIG,
        n_bootstrap=N_BOOTSTRAP,
    )
    sens_path = save_sensitivity_table(sensitivity_output)
    logger.info("  Saved δ sensitivity table → %s", sens_path)
    logger.info("\nDELTA SENSITIVITY:\n%s",
                sensitivity_output["table"].to_string(index=False))

    # --- Generate and save figures ---
    logger.info("\nGenerating figures…")
    figures_saved = save_figures(
        results, t3,
        output_dir="results/figures",
        formats=["html"],
        n_bootstrap=N_BOOTSTRAP,
        prices=prices,
        sensitivity_output=sensitivity_output,
    )
    for name, path in figures_saved.items():
        logger.info("  Saved %s → %s", name, path)

    logger.info("\n%s", "=" * 60)
    logger.info("Analysis complete.")
    logger.info("Open results/figures/*.html to inspect interactive figures.")
    logger.info("CSV tables are in results/tables/.")
    logger.info("%s", "=" * 60)

    return {
        "results": results,
        "tables_saved": tables_saved,
        "figures_saved": figures_saved,
        "audit": audit_result,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="QME 2026 walk-forward analysis")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on synthetic data (fast smoke-test, ~30 seconds)",
    )
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Load previously saved walk_forward_results.pkl and re-generate tables/figures only",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=1e-4,
        help="Kalman filter delta (default 1e-4). Try 1e-5 and 1e-3 for sensitivity analysis.",
    )
    parser.add_argument(
        "--no-sensitivity",
        action="store_true",
        help="Skip the delta sensitivity analysis (saves ~2x runtime).",
    )
    args = parser.parse_args()

    # Update delta if overridden
    WALK_FORWARD_CONFIG["kalman_delta"] = args.delta
    if args.delta != 1e-4:
        logger.info("Using Kalman delta = %g (sensitivity run)", args.delta)

    if args.from_cache:
        pkl_path = Path("results/walk_forward_results.pkl")
        if not pkl_path.exists():
            logger.error("Cache file not found: %s", pkl_path)
            sys.exit(1)
        logger.info("Loading cached results from %s", pkl_path)
        with open(pkl_path, "rb") as f:
            results = pickle.load(f)

        from src.research.results_tables import save_tables, build_table1, build_table2, build_table3_beta_drift
        from src.research.paper_figures import save_figures
        t1 = build_table1(results, n_bootstrap=N_BOOTSTRAP)
        t2 = build_table2(results)
        t3 = build_table3_beta_drift(results)
        logger.info("\nTABLE 1:\n%s", t1.to_string(index=False))
        logger.info("\nTABLE 2 (first 6 folds):\n%s", t2.head(6).to_string(index=False))
        if not t3.empty:
            logger.info("\nTABLE 3:\n%s", t3.to_string(index=False))
        save_tables(results, n_bootstrap=N_BOOTSTRAP)
        save_figures(results, t3, formats=["html"], n_bootstrap=N_BOOTSTRAP)
        return

    if args.synthetic:
        logger.info("Running on SYNTHETIC data (smoke-test mode).")
        prices = _make_synthetic_universe(n_days=800, n_pairs=4)
    else:
        logger.info("Downloading S&P 500 price data (2020–2024)…")
        loader = DataLoader(**DATA_CONFIG)
        prices = loader.fetch_sp500_universe()
        logger.info("Downloaded price matrix: %s", prices.shape)

    run_pipeline(prices, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
