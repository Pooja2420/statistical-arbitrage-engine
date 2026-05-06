"""
Branch G: Rolling volatility threshold baseline for HMM regime detection.

Replaces the 2-state Gaussian HMM in Branch C with a simple deterministic rule:
    turbulent if spread_vol_10d > 1.5 × rolling_median_60d(spread_vol_10d)

Entry suppression is identical to Branch C; open positions are not forcibly closed.
The threshold 1.5× is calibrated to match Branch C's ~23% turbulent-state occupancy.

This answers the reviewer question: does HMM's multi-feature conditioning add
value over a simple volatility screen?

Outputs: results/tables/branch_g_results.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.research.walk_forward import WalkForwardCV, WalkForwardResult
from src.data.data_loader import DataLoader
from src.signals.kalman_filter import KalmanFilterHedge, MeanReversionSignal
from src.backtesting.engine import PairsBacktestEngine

DATA_CONFIG   = dict(start_date="2020-01-01", end_date="2024-12-31")
VOL_WINDOW    = 10    # 10-day realised spread volatility
MEDIAN_WINDOW = 60    # 60-day rolling median of vol
VOL_THRESHOLD = 1.5   # turbulent if vol > threshold × median
OUT           = BASE / "results/tables/branch_g_results.csv"


def vol_turbulent_mask(spread: np.ndarray) -> np.ndarray:
    """Return boolean array: True on days the vol threshold flags as turbulent."""
    n = len(spread)
    vol = np.full(n, np.nan)
    for i in range(VOL_WINDOW - 1, n):
        vol[i] = np.std(spread[i - VOL_WINDOW + 1: i + 1], ddof=1)

    med = pd.Series(vol).rolling(MEDIAN_WINDOW, min_periods=20).median().values
    with np.errstate(invalid="ignore"):
        turbulent = vol > VOL_THRESHOLD * med
    turbulent[np.isnan(vol) | np.isnan(med)] = False
    return turbulent


class BranchGCV(WalkForwardCV):
    """WalkForwardCV subclass that replaces HMM with rolling-vol regime detection."""

    def _run_pair_kalman_hmm(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
    ) -> Optional[Tuple]:
        """Branch G: Kalman + rolling-vol threshold entry suppression."""
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        for df in (train_prices, test_prices):
            if ta not in df.columns or tb not in df.columns:
                return None

        # ── Kalman (identical to Branch B / C) ──────────────────────────────
        kf = KalmanFilterHedge(delta=self.kalman_delta, zscore_window=30)
        train_a, train_b = train_prices[ta], train_prices[tb]
        train_out = kf.fit(train_a, train_b)

        final_beta = float(train_out["beta"].iloc[-1])
        final_P    = float(train_out["variance"].iloc[-1])
        log_a_tr   = np.log(train_a.values)
        log_b_tr   = np.log(train_b.values)
        R = float(np.var(log_a_tr - final_beta * log_b_tr))
        if R <= 0:
            R = 1e-4

        test_a, test_b = test_prices[ta], test_prices[tb]
        log_a_ts = np.log(test_a.values)
        log_b_ts = np.log(test_b.values)
        n_test   = len(log_a_ts)

        betas_test = np.empty(n_test)
        beta, P = final_beta, final_P
        for t in range(n_test):
            beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
            betas_test[t] = beta

        beta_series = pd.Series(betas_test, index=test_prices.index)

        # ── Z-score (with 60-day warm-up from train tail) ────────────────────
        warmup_days = 60
        warm_beta   = train_out["beta"].iloc[-warmup_days:]
        warm_a      = train_a.iloc[-warmup_days:]
        warm_b      = train_b.iloc[-warmup_days:]
        warm_spread = np.log(warm_a.values) - warm_beta.values * np.log(warm_b.values)
        test_spread_arr = log_a_ts - betas_test * log_b_ts

        combined_spread = pd.Series(
            np.concatenate([warm_spread, test_spread_arr]),
            index=pd.concat([
                pd.Series(index=warm_a.index),
                pd.Series(index=test_a.index),
            ]).index,
        )
        roll_mean  = combined_spread.rolling(60, min_periods=10).mean()
        roll_std   = combined_spread.rolling(60, min_periods=10).std()
        zscore_full = (combined_spread - roll_mean) / roll_std.replace(0, np.nan)
        zscore_test = zscore_full.loc[test_prices.index]
        test_spread_series = pd.Series(test_spread_arr, index=test_prices.index,
                                       name="spread")

        # ── Branch G regime: rolling vol threshold ────────────────────────────
        # Use only OOS spread for the vol mask (causal: rolling window computed forward)
        turbulent_oos = vol_turbulent_mask(test_spread_arr)
        turbulent_series = pd.Series(turbulent_oos, index=test_prices.index)

        # ── Generate raw signals then suppress turbulent-day entries ─────────
        raw_signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        raw_signals = signal_gen.generate(raw_signal_input)

        # Suppress new entries on turbulent days (open positions NOT closed)
        # Mirrors HMM filter_signals logic: also blocks direction reversals on
        # turbulent days.  raw_signals is a pd.Series {-1, 0, +1}.
        filtered_signals = raw_signals.copy()
        position = 0
        for date in filtered_signals.index:
            raw_sig = int(raw_signals.loc[date])
            is_turb = bool(turbulent_series.loc[date])

            if position == 0:
                if is_turb and raw_sig != 0:
                    filtered_signals.loc[date] = 0   # suppress entry
                else:
                    position = raw_sig
            else:
                if raw_sig == 0:
                    position = 0
                elif raw_sig == -position and is_turb:
                    # direction reversal in turbulent regime — suppress
                    filtered_signals.loc[date] = 0
                else:
                    position = raw_sig

        # ── Beta drift ───────────────────────────────────────────────────────
        delta_beta = np.diff(betas_test)
        beta_drift_monthly = float(
            np.std(delta_beta) / (np.mean(np.abs(betas_test)) + 1e-9) * np.sqrt(21)
        )

        # ── Backtest ─────────────────────────────────────────────────────────
        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=filtered_signals,
                hedge_ratio=beta_series,
            )
        except Exception:
            return None

        # Return same tuple shape as _run_pair_kalman_hmm
        turb_pct = float(turbulent_series.mean() * 100)
        regime_summary = {
            "pair": f"{ta}/{tb}",
            "hmm_fitted": False,
            "fallback_used": False,
            "oos_turbulent_pct": turb_pct,
        }
        return metrics, beta_drift_monthly, regime_summary


def main():
    print("Loading price data…")
    loader = DataLoader(**DATA_CONFIG)
    prices = loader.fetch_sp500_universe()

    print("Running Branch G (Kalman + rolling-vol threshold)…")
    cv = BranchGCV()
    result_g = cv.run_branch(prices, "kalman_hmm")   # uses the patched method

    fold_sharpes = result_g.fold_sharpes()
    fold_mdds    = result_g.fold_max_drawdowns()

    # Reference values from existing pipeline results
    ref = {
        "B: Kalman":       dict(sharpe=-2.080, mdd=-0.31, n_trades=932),
        "C: Kalman+HMM":   dict(sharpe=-1.671, mdd=-0.22, n_trades=508),
    }

    rows = []
    for name, vals in ref.items():
        rows.append({"Branch": name, **vals, "turb_pct": "23%"})
    rows.append({
        "Branch":   "G: Kalman+VolThresh",
        "sharpe":   round(float(np.mean(fold_sharpes)), 3),
        "mdd":      round(float(np.mean(fold_mdds)) * 100, 2),
        "n_trades": result_g.total_trades,
        "turb_pct": "~varies",
    })

    df = pd.DataFrame(rows)
    print("\n=== Branch G Results ===")
    print(df.to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
