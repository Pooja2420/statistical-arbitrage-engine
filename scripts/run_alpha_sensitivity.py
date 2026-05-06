"""
Branch F alpha (variance_scale) sensitivity analysis.

Patches variance_scale in _run_pair_kalman_vgate and runs only the
kalman_vgate branch for each alpha value.  Far faster than a full pipeline
re-run because only one branch is executed.

Outputs: results/tables/alpha_sensitivity.csv
"""

import sys, types, numpy as np, pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.research.walk_forward import WalkForwardCV
from src.data.data_loader import DataLoader

DATA_CONFIG = dict(start_date="2020-01-01", end_date="2024-12-31")
ALPHAS  = [0.25, 0.50, 1.00, 2.00]
OUT     = BASE / "results/tables/alpha_sensitivity.csv"


def run_vgate_with_alpha(prices: pd.DataFrame, alpha: float) -> dict:
    """Run kalman_vgate branch with the given variance_scale (alpha)."""

    class VGateCV(WalkForwardCV):
        def _run_pair_kalman_vgate(self, pair_info, train_prices, test_prices,
                                   variance_scale=alpha):
            return super()._run_pair_kalman_vgate(
                pair_info, train_prices, test_prices, variance_scale=alpha)

    cv = VGateCV()
    result = cv.run_branch(prices, "kalman_vgate")
    fold_sharpes = result.fold_sharpes()
    fold_mdds    = result.fold_max_drawdowns()
    n_trades     = result.total_trades

    # Win rates: aggregate from fold metrics
    win_rates = []
    for fr in result.fold_results:
        if fr.metrics.n_trades > 0:
            win_rates.append(fr.metrics.win_rate)

    return {
        "alpha":             alpha,
        "fold_mean_sharpe":  round(float(np.mean(fold_sharpes)), 3),
        "fold_mean_maxdd":   round(float(np.mean(fold_mdds)),    3),
        "n_trades_total":    n_trades,
        "mean_win_rate_pct": round(float(np.mean(win_rates)) * 100, 1) if win_rates else float("nan"),
    }


def main():
    print("Loading price data…")
    loader = DataLoader(**DATA_CONFIG)
    prices = loader.fetch_sp500_universe()

    rows = []
    for alpha in ALPHAS:
        print(f"Running alpha={alpha}…")
        row = run_vgate_with_alpha(prices, alpha)
        print(f"  fold-mean Sharpe={row['fold_mean_sharpe']:.3f}, "
              f"MaxDD={row['fold_mean_maxdd']:.3f}, "
              f"N trades={row['n_trades_total']}, "
              f"win rate={row['mean_win_rate_pct']:.1f}%")
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n=== Branch F Alpha Sensitivity ===")
    print(df.to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
