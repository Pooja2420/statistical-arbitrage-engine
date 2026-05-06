"""
Compute gross (pre-cost) Sharpe ratios from walk-forward results.

Adds back the annualised transaction cost drag to net returns, using the
per-trade cost model: 28 bps round-trip on $100K position per pair.
Outputs results/tables/gross_sharpe.csv.
"""

import numpy as np
import pandas as pd
from pathlib import Path

BASE    = Path(__file__).resolve().parent.parent
TABLE1  = BASE / "results/tables/table1_ols_vs_kalman.csv"
OUT     = BASE / "results/tables/gross_sharpe.csv"

CAPITAL      = 1_000_000   # $1M
POSITION_PCT = 0.10        # 10% per pair
COST_BPS     = 28          # 28 bps round-trip
OOS_YEARS    = 4.0         # approximate OOS span (late 2020 – late 2024)


def main():
    t1 = pd.read_csv(TABLE1)
    print(t1.to_string())

    position_size = CAPITAL * POSITION_PCT       # $100K per pair
    cost_per_trade = position_size * COST_BPS / 10_000  # $280

    rows = []
    for _, row in t1.iterrows():
        n_trades      = float(row["N Trades (pooled)"])
        net_return    = float(row["Ann. Return (%)"])
        ann_vol       = float(row["Volatility (%)"])
        net_sharpe    = float(row["Sharpe"])

        total_cost    = n_trades * cost_per_trade
        ann_cost_pct  = (total_cost / CAPITAL / OOS_YEARS) * 100

        gross_return  = net_return + ann_cost_pct
        gross_sharpe  = gross_return / ann_vol if ann_vol > 0 else float("nan")

        rows.append({
            "Branch":          row["Branch"],
            "Net Sharpe":      round(net_sharpe, 3),
            "N Trades":        int(n_trades),
            "Cost drag (%/yr)": round(ann_cost_pct, 2),
            "Gross Return (%)": round(gross_return, 2),
            "Ann Vol (%)":     round(ann_vol, 2),
            "Gross Sharpe":    round(gross_sharpe, 2),
        })

    result = pd.DataFrame(rows)
    print("\n=== Gross Sharpe Analysis ===")
    print(result.to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
