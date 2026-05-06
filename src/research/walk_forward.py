"""
Walk-forward cross-validation for pairs trading strategies.

Design
------
Standard backtests use a single train/test split, which:
  - Overstates statistical significance (one data point)
  - Cannot detect strategy decay across distinct market regimes
  - Gives wide, unquantified confidence intervals on Sharpe ratios

Walk-forward CV addresses all three issues by rolling a train window
forward in time, each time evaluating performance on a fresh, unseen
test window.  Pooling OOS returns across all folds gives a realistic
distribution of performance from which we can compute bootstrap CIs.

Fold design (defaults)
----------------------
  train_days : 252  (1 year)
  test_days  : 126  (6 months)
  step_days  :  63  (quarterly roll)

With 2020-01-01 → 2024-12-31 (≈1258 trading days) this yields ~14 folds
covering four structurally distinct regimes: COVID crash, QE recovery,
Fed rate-hike cycle, AI-driven sector concentration.

Branches evaluated
------------------
  'ols'    — static OLS hedge ratio estimated once on train window
  'kalman' — Kalman-filtered hedge ratio, initialized on train, updated
             online during test window
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtesting.engine import BacktestConfig, PairsBacktestEngine, PerformanceMetrics
from src.signals.cointegration import PairScanner, estimate_hedge_ratio, compute_spread, estimate_half_life
from src.signals.kalman_filter import KalmanFilterHedge, MeanReversionSignal, MeanReversionSignalAdaptive
from src.signals.hmm_regime import PairHMMRegime, summarise_regime_states

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class FoldResult:
    """Performance metrics and metadata for a single walk-forward fold."""

    fold_idx: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    branch: str
    n_pairs_selected: int
    metrics: PerformanceMetrics
    pair_names: List[str] = field(default_factory=list)
    beta_drift_rates: Dict[str, float] = field(default_factory=dict)
    adaptive_deltas: Dict[str, float] = field(default_factory=dict)
    regime_summaries: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.metrics.to_dict()
        d.update({
            "fold_idx": self.fold_idx,
            "train_start": str(self.train_start.date()),
            "train_end": str(self.train_end.date()),
            "test_start": str(self.test_start.date()),
            "test_end": str(self.test_end.date()),
            "branch": self.branch,
            "n_pairs_selected": self.n_pairs_selected,
        })
        return d


@dataclass
class WalkForwardResult:
    """Aggregated results across all folds for a single branch."""

    branch: str
    fold_results: List[FoldResult] = field(default_factory=list)

    @property
    def n_folds(self) -> int:
        return len(self.fold_results)

    @property
    def pooled_daily_returns(self) -> pd.Series:
        """Concatenate OOS daily returns across all folds."""
        parts = [f.metrics.daily_returns for f in self.fold_results
                 if f.metrics.n_trades > 0]
        if not parts:
            return pd.Series(dtype=float)
        return pd.concat(parts).sort_index()

    @property
    def pooled_trade_returns(self) -> List[float]:
        """All trade-level return_pct values across all folds."""
        returns = []
        for fold in self.fold_results:
            returns.extend([t.return_pct for t in fold.metrics.trades if t.exit_date is not None])
        return returns

    @property
    def total_trades(self) -> int:
        return sum(f.metrics.n_trades for f in self.fold_results)

    def fold_sharpes(self) -> List[float]:
        return [f.metrics.sharpe_ratio for f in self.fold_results]

    def fold_max_drawdowns(self) -> List[float]:
        return [f.metrics.max_drawdown for f in self.fold_results]

    def summary_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([f.to_dict() for f in self.fold_results])

    def aggregate_stats(self) -> dict:
        """Mean and std of key metrics across folds."""
        sharpes = self.fold_sharpes()
        mdds = self.fold_max_drawdowns()
        ann_rets = [f.metrics.annualised_return for f in self.fold_results]
        n_trades = [f.metrics.n_trades for f in self.fold_results]
        return {
            "branch": self.branch,
            "n_folds": self.n_folds,
            "total_trades": self.total_trades,
            "mean_sharpe": float(np.mean(sharpes)),
            "std_sharpe": float(np.std(sharpes)),
            "mean_max_drawdown": float(np.mean(mdds)),
            "std_max_drawdown": float(np.std(mdds)),
            "mean_ann_return": float(np.mean(ann_rets)),
            "mean_n_trades_per_fold": float(np.mean(n_trades)),
        }


# ---------------------------------------------------------------------------
# Main walk-forward class
# ---------------------------------------------------------------------------


class WalkForwardCV:
    """
    Walk-forward cross-validation for pairs trading.

    Parameters
    ----------
    train_days : int
        Number of trading days in each training window (default 252 = 1 year).
    test_days : int
        Number of trading days in each test window (default 126 = 6 months).
    step_days : int
        Number of days to advance the window each fold (default 63 = 1 quarter).
    top_k_pairs : int
        Maximum number of pairs to trade per fold (selected by EG p-value).
    kalman_delta : float
        Process noise scalar for the Kalman filter.
    entry_z, exit_z, stop_z : float
        Signal thresholds for MeanReversionSignal.
    backtest_config : BacktestConfig, optional
        Cost and sizing parameters passed to PairsBacktestEngine.
    """

    def __init__(
        self,
        train_days: int = 252,
        test_days: int = 126,
        step_days: int = 63,
        top_k_pairs: int = 10,
        kalman_delta: float = 1e-4,
        entry_z: float = 2.0,
        exit_z: float = 1.0,
        stop_z: float = 4.0,
        backtest_config: Optional[BacktestConfig] = None,
    ) -> None:
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days
        self.top_k_pairs = top_k_pairs
        self.kalman_delta = kalman_delta
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.config = backtest_config or BacktestConfig()

    # ------------------------------------------------------------------
    # Fold date generation
    # ------------------------------------------------------------------

    def get_fold_dates(
        self, index: pd.DatetimeIndex
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        """
        Generate fold boundaries (train_start, train_end, test_start, test_end).

        Parameters
        ----------
        index : pd.DatetimeIndex
            Full price data index (trading days only).

        Returns
        -------
        List of (train_start, train_end, test_start, test_end) tuples.
        Each boundary is the actual calendar date at that position.
        """
        folds = []
        n = len(index)
        required = self.train_days + self.test_days
        i = 0
        while i + required <= n:
            train_start = index[i]
            train_end = index[i + self.train_days - 1]
            test_start = index[i + self.train_days]
            test_end = index[min(i + self.train_days + self.test_days - 1, n - 1)]
            folds.append((train_start, train_end, test_start, test_end))
            i += self.step_days
        logger.info("Generated %d walk-forward folds.", len(folds))
        return folds

    # ------------------------------------------------------------------
    # Single fold: pair selection
    # ------------------------------------------------------------------

    def _select_pairs(
        self,
        prices: pd.DataFrame,
    ) -> List[dict]:
        """
        Run PairScanner on prices and return top-K pairs sorted by EG p-value.

        Returns list of dicts with keys: ticker_a, ticker_b, hedge_ratio,
        half_life, eg_pvalue.
        """
        scanner = PairScanner(prices, eg_pvalue_threshold=0.05, min_half_life=5.0, max_half_life=60.0)
        report = scanner.scan()
        pairs = report.cointegrated_pairs

        if not pairs:
            logger.warning("No cointegrated pairs found in this fold's train window.")
            return []

        # Sort by EG p-value (most cointegrated first) and take top K
        pairs.sort(key=lambda p: p.eg_pvalue)
        selected = pairs[: self.top_k_pairs]
        return [
            {
                "ticker_a": p.ticker_a,
                "ticker_b": p.ticker_b,
                "hedge_ratio": p.hedge_ratio,
                "half_life": p.half_life,
                "eg_pvalue": p.eg_pvalue,
            }
            for p in selected
        ]

    # ------------------------------------------------------------------
    # OLS branch: single pair, single fold
    # ------------------------------------------------------------------

    def _run_pair_ols(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
    ) -> Optional[PerformanceMetrics]:
        """
        Backtest one pair using static OLS hedge ratio.

        Hedge ratio estimated on train window only; held fixed in test window.
        Z-score computed on a rolling 30-day window within the test period
        (using the last 30 days of train as warm-up for the first test values).
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        # Use train hedge ratio (already computed during pair selection)
        beta = pair_info["hedge_ratio"]

        # Build spread over [last 60 train days + full test window] for warm-up
        warmup_days = 60
        warm_a = train_prices[ta].iloc[-warmup_days:]
        warm_b = train_prices[tb].iloc[-warmup_days:]
        test_a = test_prices[ta]
        test_b = test_prices[tb]

        combined_a = pd.concat([warm_a, test_a])
        combined_b = pd.concat([warm_b, test_b])

        spread = compute_spread(combined_a, combined_b, beta)
        roll_mean = spread.rolling(60, min_periods=10).mean()
        roll_std = spread.rolling(60, min_periods=10).std()
        zscore = ((spread - roll_mean) / roll_std.replace(0, np.nan))

        # Slice to test window only
        zscore_test = zscore.loc[test_prices.index]
        spread_test = spread.loc[test_prices.index]

        # Constant beta series (static OLS)
        beta_series = pd.Series(beta, index=test_prices.index)

        # Generate signals
        signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        signals = signal_gen.generate(signal_input)

        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics
        except Exception as exc:
            logger.debug("OLS backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Kalman branch: single pair, single fold
    # ------------------------------------------------------------------

    def _run_pair_kalman(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
    ) -> Optional[Tuple[PerformanceMetrics, float]]:
        """
        Backtest one pair using Kalman-filtered hedge ratio.

        The Kalman filter is initialized on the train window.  The final
        state (beta, P) from the train window is used as the starting point
        for online updates during the test window.  This ensures the OOS
        hedge ratio estimate carries no look-ahead information.

        Returns
        -------
        (metrics, beta_drift_rate) or None on failure.
        beta_drift_rate = std(Δβ_t) / mean(|β_t|) per month, measuring
        how fast the hedge ratio moves (used for subgroup analysis).
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        kf = KalmanFilterHedge(delta=self.kalman_delta, zscore_window=30)

        # Fit on train to get initialized state
        train_a = train_prices[ta]
        train_b = train_prices[tb]
        train_out = kf.fit(train_a, train_b)

        # Extract terminal state for warm-start in test window
        final_beta = float(train_out["beta"].iloc[-1])
        final_P = float(train_out["variance"].iloc[-1])
        # Recompute R from train residuals (observation noise)
        log_a_tr = np.log(train_a.values)
        log_b_tr = np.log(train_b.values)
        R = float(np.var(log_a_tr - final_beta * log_b_tr))
        if R <= 0:
            R = 1e-4

        # Run Kalman online over test window, starting from train terminal state
        test_a = test_prices[ta]
        test_b = test_prices[tb]
        log_a_ts = np.log(test_a.values)
        log_b_ts = np.log(test_b.values)
        n_test = len(log_a_ts)

        betas_test = np.empty(n_test)
        beta = final_beta
        P = final_P
        for t in range(n_test):
            beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
            betas_test[t] = beta

        beta_series = pd.Series(betas_test, index=test_prices.index)

        # Compute spread and z-score over [last 60 train + test] for warm-up
        warmup_days = 60
        warm_beta = train_out["beta"].iloc[-warmup_days:]
        warm_a = train_a.iloc[-warmup_days:]
        warm_b = train_b.iloc[-warmup_days:]
        warm_spread = np.log(warm_a.values) - warm_beta.values * np.log(warm_b.values)
        test_spread = log_a_ts - betas_test * log_b_ts

        combined_spread = pd.Series(
            np.concatenate([warm_spread, test_spread]),
            index=pd.concat([pd.Series(index=warm_a.index), pd.Series(index=test_a.index)]).index,
        )
        roll_mean = combined_spread.rolling(60, min_periods=10).mean()
        roll_std = combined_spread.rolling(60, min_periods=10).std()
        zscore_full = (combined_spread - roll_mean) / roll_std.replace(0, np.nan)
        zscore_test = zscore_full.loc[test_prices.index]

        # Compute beta drift rate (for subgroup analysis)
        delta_beta = np.diff(betas_test)
        beta_drift_rate = float(np.std(delta_beta) / (np.mean(np.abs(betas_test)) + 1e-9))
        # Scale to per-month (≈21 trading days)
        beta_drift_rate_monthly = beta_drift_rate * np.sqrt(21)

        # Generate signals
        signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        signals = signal_gen.generate(signal_input)

        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics, beta_drift_rate_monthly
        except Exception as exc:
            logger.debug("Kalman backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Kalman + HMM branch: single pair, single fold
    # ------------------------------------------------------------------

    def _run_pair_kalman_hmm(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
    ) -> Optional[Tuple[PerformanceMetrics, float, dict]]:
        """
        Backtest one pair using Kalman-filtered hedge ratio + HMM regime filter.

        Steps
        -----
        1. Run Kalman on train window to get terminal state (beta_T, P_T, R).
        2. Fit a 2-state GaussianHMM on the train-window spread using
           pair-specific features [realised_vol, autocorr_lag1, adf_pvalue].
        3. Continue Kalman online over the test window.
        4. Apply HMM Viterbi decoding on the test spread.
        5. Suppress entry signals on turbulent-regime days.
        6. Run backtest with filtered signals.

        Returns
        -------
        (metrics, beta_drift_rate_monthly, regime_summary_dict) or None.
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        # --- Step 1 & 3: Kalman (identical to _run_pair_kalman) ---
        kf = KalmanFilterHedge(delta=self.kalman_delta, zscore_window=30)
        train_a = train_prices[ta]
        train_b = train_prices[tb]
        train_out = kf.fit(train_a, train_b)

        final_beta = float(train_out["beta"].iloc[-1])
        final_P = float(train_out["variance"].iloc[-1])
        log_a_tr = np.log(train_a.values)
        log_b_tr = np.log(train_b.values)
        R = float(np.var(log_a_tr - final_beta * log_b_tr))
        if R <= 0:
            R = 1e-4

        test_a = test_prices[ta]
        test_b = test_prices[tb]
        log_a_ts = np.log(test_a.values)
        log_b_ts = np.log(test_b.values)
        n_test = len(log_a_ts)

        betas_test = np.empty(n_test)
        beta = final_beta
        P = final_P
        for t in range(n_test):
            beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
            betas_test[t] = beta

        beta_series = pd.Series(betas_test, index=test_prices.index)

        # Spread and z-score (warm-up from last 60 train days)
        warmup_days = 60
        warm_beta = train_out["beta"].iloc[-warmup_days:]
        warm_a = train_a.iloc[-warmup_days:]
        warm_b = train_b.iloc[-warmup_days:]
        warm_spread = np.log(warm_a.values) - warm_beta.values * np.log(warm_b.values)
        test_spread_arr = log_a_ts - betas_test * log_b_ts

        combined_spread = pd.Series(
            np.concatenate([warm_spread, test_spread_arr]),
            index=pd.concat([pd.Series(index=warm_a.index), pd.Series(index=test_a.index)]).index,
        )
        roll_mean = combined_spread.rolling(60, min_periods=10).mean()
        roll_std = combined_spread.rolling(60, min_periods=10).std()
        zscore_full = (combined_spread - roll_mean) / roll_std.replace(0, np.nan)
        zscore_test = zscore_full.loc[test_prices.index]

        test_spread_series = pd.Series(test_spread_arr, index=test_prices.index, name="spread")

        # --- Step 2: Fit HMM on train spread ---
        train_spread_series = pd.Series(
            log_a_tr - train_out["beta"].values * log_b_tr,
            index=train_a.index,
            name="spread",
        )
        hmm = PairHMMRegime(n_states=2, n_iter=100, random_state=42)
        fit_result = hmm.fit(train_spread_series)

        # --- Step 4–5: Decode OOS states and filter signals ---
        raw_signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        raw_signals = signal_gen.generate(raw_signal_input)
        filtered_signals = hmm.filter_signals(raw_signals, test_spread_series)

        # --- Regime diagnostics ---
        oos_states = hmm.predict_states(test_spread_series)
        regime_summary = summarise_regime_states(
            f"{ta}/{tb}", fit_result, oos_states
        )

        # --- Beta drift rate ---
        delta_beta = np.diff(betas_test)
        beta_drift_rate = float(np.std(delta_beta) / (np.mean(np.abs(betas_test)) + 1e-9))
        beta_drift_rate_monthly = beta_drift_rate * np.sqrt(21)

        # --- Step 6: Backtest ---
        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=filtered_signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics, beta_drift_rate_monthly, regime_summary
        except Exception as exc:
            logger.debug("Kalman+HMM backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Branch D: OLS with maximum holding cap (mechanism isolation)
    # ------------------------------------------------------------------

    def _run_pair_ols_capped(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
        max_holding_days: int = 3,
    ) -> Optional[PerformanceMetrics]:
        """
        Backtest one pair using static OLS hedge ratio with a forced holding cap.

        Identical to ``_run_pair_ols()`` in every respect — same beta, same
        z-score, same signals — except that ``BacktestConfig.max_holding_days``
        is overridden to ``max_holding_days`` (default 3 days, matching Kalman's
        empirical 2.2-day average).

        Purpose
        -------
        This branch isolates whether Kalman's drawdown reduction arises from the
        *mechanical* effect of shorter holding periods (Branch D matching Kalman
        hold length) vs *structural* hedge ratio adaptation (Branch B's dynamic β).
        If Branch D achieves similar drawdown reduction to Branch B, the advantage
        is mechanical.  If Branch B still substantially outperforms Branch D on
        drawdown, the residual is attributable to genuine hedge ratio adaptation.
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        beta = pair_info["hedge_ratio"]

        warmup_days = 60
        warm_a = train_prices[ta].iloc[-warmup_days:]
        warm_b = train_prices[tb].iloc[-warmup_days:]
        test_a = test_prices[ta]
        test_b = test_prices[tb]

        combined_a = pd.concat([warm_a, test_a])
        combined_b = pd.concat([warm_b, test_b])

        spread = compute_spread(combined_a, combined_b, beta)
        roll_mean = spread.rolling(60, min_periods=10).mean()
        roll_std = spread.rolling(60, min_periods=10).std()
        zscore = ((spread - roll_mean) / roll_std.replace(0, np.nan))

        zscore_test = zscore.loc[test_prices.index]
        beta_series = pd.Series(beta, index=test_prices.index)

        signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        signals = signal_gen.generate(signal_input)

        # Build a modified config with the capped holding period
        capped_config = BacktestConfig(
            initial_capital=self.config.initial_capital,
            position_size_pct=self.config.position_size_pct,
            transaction_cost_bps=self.config.transaction_cost_bps,
            slippage_bps=self.config.slippage_bps,
            stop_loss_pct=self.config.stop_loss_pct,
            max_holding_days=max_holding_days,
        )

        engine = PairsBacktestEngine(capped_config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics
        except Exception as exc:
            logger.debug("OLS-capped backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Branch E: Adaptive-δ Kalman (per-pair δ proportional to β-drift)
    # ------------------------------------------------------------------

    def _run_pair_kalman_adaptive(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
        baseline_delta: float = 1e-4,
        delta_scale: float = 0.01,
        delta_min: float = 1e-5,
        delta_max: float = 1e-3,
    ) -> Optional[Tuple[PerformanceMetrics, float, float]]:
        """
        Backtest one pair using a per-pair adaptive Kalman δ.

        Method
        ------
        1. Run a standard Kalman pass over the training window with the
           baseline δ (default 1e-4) to estimate the β-drift rate for
           this specific pair.
        2. Compute:
               drift_rate = std(Δβ_train) / mean(|β_train|) * 21  (monthly)
        3. Map to an adaptive delta:
               delta_adaptive = clip(drift_rate * delta_scale, delta_min, delta_max)
           This scaling maps the median drift rate (~0.01/month) to δ ≈ 1e-4.
        4. Re-run the Kalman filter on both train and test windows using
           delta_adaptive.
        5. Signal generation, spread, z-score identical to ``_run_pair_kalman()``.

        Returns
        -------
        (metrics, delta_adaptive, beta_drift_rate_monthly) or None on failure.
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        train_a = train_prices[ta]
        train_b = train_prices[tb]
        test_a = test_prices[ta]
        test_b = test_prices[tb]

        # --- Step 1: Baseline Kalman pass on train window to estimate drift ---
        # zscore_window=60 matches the methodology (Section 4); only beta/variance
        # columns are used from this pass — not the internal z-score.
        kf_baseline = KalmanFilterHedge(delta=baseline_delta, zscore_window=60)
        train_out_baseline = kf_baseline.fit(train_a, train_b)

        betas_train = train_out_baseline["beta"].values
        delta_beta_train = np.diff(betas_train)
        drift_rate_monthly = float(
            np.std(delta_beta_train) / (np.mean(np.abs(betas_train)) + 1e-9) * 21
        )

        # --- Step 2: Map drift rate to adaptive delta ---
        delta_adaptive = float(np.clip(drift_rate_monthly * delta_scale, delta_min, delta_max))

        # --- Step 3: Re-run Kalman with adaptive delta ---
        kf = KalmanFilterHedge(delta=delta_adaptive, zscore_window=60)
        train_out = kf.fit(train_a, train_b)

        final_beta = float(train_out["beta"].iloc[-1])
        final_P = float(train_out["variance"].iloc[-1])
        log_a_tr = np.log(train_a.values)
        log_b_tr = np.log(train_b.values)
        R = float(np.var(log_a_tr - final_beta * log_b_tr))
        if R <= 0:
            R = 1e-4

        # --- Step 4: Online Kalman update over test window ---
        log_a_ts = np.log(test_a.values)
        log_b_ts = np.log(test_b.values)
        n_test = len(log_a_ts)

        betas_test = np.empty(n_test)
        beta = final_beta
        P = final_P
        for t in range(n_test):
            beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
            betas_test[t] = beta

        beta_series = pd.Series(betas_test, index=test_prices.index)

        # Spread and z-score with warm-up from last 60 train days
        warmup_days = 60
        warm_beta = train_out["beta"].iloc[-warmup_days:]
        warm_a = train_a.iloc[-warmup_days:]
        warm_b = train_b.iloc[-warmup_days:]
        warm_spread = np.log(warm_a.values) - warm_beta.values * np.log(warm_b.values)
        test_spread = log_a_ts - betas_test * log_b_ts

        combined_spread = pd.Series(
            np.concatenate([warm_spread, test_spread]),
            index=pd.concat([pd.Series(index=warm_a.index), pd.Series(index=test_a.index)]).index,
        )
        roll_mean = combined_spread.rolling(60, min_periods=10).mean()
        roll_std = combined_spread.rolling(60, min_periods=10).std()
        zscore_full = (combined_spread - roll_mean) / roll_std.replace(0, np.nan)
        zscore_test = zscore_full.loc[test_prices.index]

        # Generate signals (identical to standard Kalman branch)
        signal_input = pd.DataFrame({"zscore": zscore_test})
        signal_gen = MeanReversionSignal(
            entry_z=self.entry_z, exit_z=self.exit_z, stop_z=self.stop_z
        )
        signals = signal_gen.generate(signal_input)

        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics, delta_adaptive, drift_rate_monthly
        except Exception as exc:
            logger.debug("Kalman-adaptive backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Branch F: Kalman with posterior variance entry gate (VGate)
    # ------------------------------------------------------------------

    def _run_pair_kalman_vgate(
        self,
        pair_info: dict,
        train_prices: pd.DataFrame,
        test_prices: pd.DataFrame,
        variance_scale: float = 0.5,
    ) -> Optional[Tuple[PerformanceMetrics, float]]:
        """
        Backtest one pair using Kalman-filtered hedge ratio with a posterior
        variance entry gate (Branch F).

        Identical to ``_run_pair_kalman()`` except that the entry threshold is
        dynamically widened proportionally to the Kalman posterior variance P_t:

            entry_z_t = entry_z + variance_scale * (P_t / P_bar_20)

        This directly addresses the Signal Quality Paradox: entries during
        high-β-uncertainty periods are filtered out, improving signal-exit win rate.

        Returns
        -------
        (metrics, beta_drift_rate_monthly) or None on failure.
        """
        ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]

        if ta not in train_prices.columns or tb not in train_prices.columns:
            return None
        if ta not in test_prices.columns or tb not in test_prices.columns:
            return None

        # zscore_window=60 matches the methodology; only beta/variance used from fit().
        kf = KalmanFilterHedge(delta=self.kalman_delta, zscore_window=60)
        train_a = train_prices[ta]
        train_b = train_prices[tb]
        train_out = kf.fit(train_a, train_b)

        final_beta = float(train_out["beta"].iloc[-1])
        final_P = float(train_out["variance"].iloc[-1])
        log_a_tr = np.log(train_a.values)
        log_b_tr = np.log(train_b.values)
        R = float(np.var(log_a_tr - final_beta * log_b_tr))
        if R <= 0:
            R = 1e-4

        test_a = test_prices[ta]
        test_b = test_prices[tb]
        log_a_ts = np.log(test_a.values)
        log_b_ts = np.log(test_b.values)
        n_test = len(log_a_ts)

        betas_test = np.empty(n_test)
        variances_test = np.empty(n_test)
        beta = final_beta
        P = final_P
        for t in range(n_test):
            beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
            betas_test[t] = beta
            variances_test[t] = P

        beta_series = pd.Series(betas_test, index=test_prices.index)
        variance_series = pd.Series(variances_test, index=test_prices.index, name="variance")

        # Spread and z-score with warm-up
        warmup_days = 60
        warm_beta = train_out["beta"].iloc[-warmup_days:]
        warm_a = train_a.iloc[-warmup_days:]
        warm_b = train_b.iloc[-warmup_days:]
        warm_spread = np.log(warm_a.values) - warm_beta.values * np.log(warm_b.values)
        test_spread_arr = log_a_ts - betas_test * log_b_ts

        combined_spread = pd.Series(
            np.concatenate([warm_spread, test_spread_arr]),
            index=pd.concat([pd.Series(index=warm_a.index), pd.Series(index=test_a.index)]).index,
        )
        roll_mean = combined_spread.rolling(60, min_periods=10).mean()
        roll_std = combined_spread.rolling(60, min_periods=10).std()
        zscore_full = (combined_spread - roll_mean) / roll_std.replace(0, np.nan)
        zscore_test = zscore_full.loc[test_prices.index]

        # Beta drift rate
        delta_beta = np.diff(betas_test)
        beta_drift_rate = float(np.std(delta_beta) / (np.mean(np.abs(betas_test)) + 1e-9))
        beta_drift_rate_monthly = beta_drift_rate * np.sqrt(21)

        # Variance-gated signal generation
        signal_input = pd.DataFrame({
            "zscore": zscore_test,
            "variance": variance_series,
        })
        signal_gen = MeanReversionSignalAdaptive(
            entry_z=self.entry_z,
            exit_z=self.exit_z,
            stop_z=self.stop_z,
            variance_scale=variance_scale,
            variance_window=20,
        )
        signals = signal_gen.generate(signal_input)

        engine = PairsBacktestEngine(self.config)
        try:
            metrics = engine.run(
                price_a=test_a,
                price_b=test_b,
                signals=signals,
                hedge_ratio=beta_series,
                pair_name=f"{ta}/{tb}",
                zscore=zscore_test,
            )
            return metrics, beta_drift_rate_monthly
        except Exception as exc:
            logger.debug("Kalman-VGate backtest failed for %s/%s: %s", ta, tb, exc)
            return None

    # ------------------------------------------------------------------
    # Combine pair-level backtests into a portfolio-level result
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_pair_metrics(
        pair_metrics: List[PerformanceMetrics],
        test_index: pd.DatetimeIndex,
        initial_capital: float,
    ) -> PerformanceMetrics:
        """
        Combine per-pair equity curves into a single equal-weighted portfolio.

        Each pair gets 1/N of the daily return contribution.  The combined
        equity curve starts at initial_capital and compounds per-pair returns
        equally.
        """
        from src.backtesting.engine import PairsBacktestEngine

        if not pair_metrics:
            # Return zero-performance metrics
            zero_equity = pd.Series(initial_capital, index=test_index)
            zero_returns = pd.Series(0.0, index=test_index)
            return PairsBacktestEngine._compute_metrics(zero_equity, zero_returns, [], initial_capital)

        # Align all daily return series to common test index
        n = len(pair_metrics)
        daily_return_frames = []
        for m in pair_metrics:
            r = m.daily_returns.reindex(test_index, fill_value=0.0)
            daily_return_frames.append(r)

        combined_returns = pd.concat(daily_return_frames, axis=1).mean(axis=1)
        combined_returns.name = "daily_return"

        equity = initial_capital * (1 + combined_returns).cumprod()
        equity.name = "equity"

        all_trades = []
        for m in pair_metrics:
            all_trades.extend(m.trades)

        return PairsBacktestEngine._compute_metrics(equity, combined_returns, all_trades, initial_capital)

    # ------------------------------------------------------------------
    # Run a single fold
    # ------------------------------------------------------------------

    def _run_fold(
        self,
        fold_idx: int,
        fold_dates: Tuple,
        prices: pd.DataFrame,
        branch: str,
    ) -> FoldResult:
        """Run pair selection + backtest for one fold and one branch."""
        train_start, train_end, test_start, test_end = fold_dates

        train_prices = prices.loc[train_start:train_end].dropna(axis=1, how="any")
        test_prices = prices.loc[test_start:test_end]

        # Drop columns missing in either window
        common_cols = train_prices.columns.intersection(test_prices.columns)
        train_prices = train_prices[common_cols]
        test_prices = test_prices[common_cols]

        logger.info(
            "Fold %d [%s → %s | OOS: %s → %s] branch=%s  universe=%d tickers",
            fold_idx, train_start.date(), train_end.date(),
            test_start.date(), test_end.date(),
            branch, len(common_cols),
        )

        # Pair selection on train window
        selected_pairs = self._select_pairs(train_prices)

        if not selected_pairs:
            logger.warning("Fold %d: no pairs selected — returning zero metrics.", fold_idx)
            zero_equity = pd.Series(self.config.initial_capital, index=test_prices.index)
            zero_returns = pd.Series(0.0, index=test_prices.index)
            zero_metrics = PairsBacktestEngine._compute_metrics(
                zero_equity, zero_returns, [], self.config.initial_capital
            )
            return FoldResult(
                fold_idx=fold_idx,
                train_start=train_start, train_end=train_end,
                test_start=test_start, test_end=test_end,
                branch=branch,
                n_pairs_selected=0,
                metrics=zero_metrics,
            )

        # Run backtest per pair
        pair_metrics_list = []
        pair_names = []
        beta_drift_rates = {}
        adaptive_deltas = {}
        regime_summaries_list = []

        for pair_info in selected_pairs:
            ta, tb = pair_info["ticker_a"], pair_info["ticker_b"]
            pair_name = f"{ta}/{tb}"

            if branch == "ols":
                result = self._run_pair_ols(pair_info, train_prices, test_prices)
                if result is not None:
                    pair_metrics_list.append(result)
                    pair_names.append(pair_name)

            elif branch == "kalman":
                result = self._run_pair_kalman(pair_info, train_prices, test_prices)
                if result is not None:
                    metrics, drift_rate = result
                    pair_metrics_list.append(metrics)
                    pair_names.append(pair_name)
                    beta_drift_rates[pair_name] = drift_rate

            elif branch == "kalman_hmm":
                result = self._run_pair_kalman_hmm(pair_info, train_prices, test_prices)
                if result is not None:
                    metrics, drift_rate, regime_summary = result
                    pair_metrics_list.append(metrics)
                    pair_names.append(pair_name)
                    beta_drift_rates[pair_name] = drift_rate
                    regime_summaries_list.append(regime_summary)

            elif branch == "ols_capped":
                result = self._run_pair_ols_capped(pair_info, train_prices, test_prices)
                if result is not None:
                    pair_metrics_list.append(result)
                    pair_names.append(pair_name)

            elif branch == "kalman_adaptive":
                result = self._run_pair_kalman_adaptive(pair_info, train_prices, test_prices)
                if result is not None:
                    metrics, delta_adap, drift_rate = result
                    pair_metrics_list.append(metrics)
                    pair_names.append(pair_name)
                    beta_drift_rates[pair_name] = drift_rate
                    adaptive_deltas[pair_name] = delta_adap

            elif branch == "kalman_vgate":
                result = self._run_pair_kalman_vgate(pair_info, train_prices, test_prices)
                if result is not None:
                    metrics, drift_rate = result
                    pair_metrics_list.append(metrics)
                    pair_names.append(pair_name)
                    beta_drift_rates[pair_name] = drift_rate

            else:
                raise ValueError(
                    f"Unknown branch: '{branch}'. "
                    f"Valid options: 'ols', 'kalman', 'kalman_hmm', "
                    f"'ols_capped', 'kalman_adaptive', 'kalman_vgate'."
                )

        # Aggregate to portfolio level
        portfolio_metrics = self._aggregate_pair_metrics(
            pair_metrics_list, test_prices.index, self.config.initial_capital
        )

        logger.info(
            "Fold %d [%s] — %d pairs, %d trades, Sharpe=%.2f",
            fold_idx, branch, len(pair_names),
            portfolio_metrics.n_trades, portfolio_metrics.sharpe_ratio,
        )

        return FoldResult(
            fold_idx=fold_idx,
            train_start=train_start, train_end=train_end,
            test_start=test_start, test_end=test_end,
            branch=branch,
            n_pairs_selected=len(pair_metrics_list),
            metrics=portfolio_metrics,
            pair_names=pair_names,
            beta_drift_rates=beta_drift_rates,
            adaptive_deltas=adaptive_deltas,
            regime_summaries=regime_summaries_list,
        )

    # ------------------------------------------------------------------
    # Public API: run one or all branches
    # ------------------------------------------------------------------

    def run_branch(
        self,
        prices: pd.DataFrame,
        branch: str,
    ) -> WalkForwardResult:
        """
        Run walk-forward cross-validation for a single branch.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price history (all dates).
        branch : str
            'ols' or 'kalman'.

        Returns
        -------
        WalkForwardResult
        """
        _VALID_BRANCHES = {"ols", "kalman", "kalman_hmm", "ols_capped", "kalman_adaptive", "kalman_vgate"}
        if branch not in _VALID_BRANCHES:
            raise ValueError(
                f"Unknown branch '{branch}'. Valid options: {sorted(_VALID_BRANCHES)}"
            )

        folds = self.get_fold_dates(prices.index)
        result = WalkForwardResult(branch=branch)

        for idx, fold_dates in enumerate(folds):
            fold_result = self._run_fold(idx + 1, fold_dates, prices, branch)
            result.fold_results.append(fold_result)

        logger.info(
            "Branch '%s' complete: %d folds, %d total trades, mean Sharpe=%.2f",
            branch, result.n_folds, result.total_trades,
            float(np.mean(result.fold_sharpes())),
        )
        return result

    def run_all_branches(
        self,
        prices: pd.DataFrame,
        branches: Optional[List[str]] = None,
    ) -> Dict[str, WalkForwardResult]:
        """
        Run walk-forward for all specified branches.

        Parameters
        ----------
        prices : pd.DataFrame
        branches : list of str, optional
            Defaults to ['ols', 'kalman'].

        Returns
        -------
        dict mapping branch name → WalkForwardResult
        """
        if branches is None:
            branches = ["ols", "kalman", "kalman_hmm", "ols_capped", "kalman_adaptive", "kalman_vgate"]

        results = {}
        for branch in branches:
            logger.info("=== Running branch: %s ===", branch)
            results[branch] = self.run_branch(prices, branch)

        return results

    # ------------------------------------------------------------------
    # Beta drift analysis (for Claim 3 subgroup analysis)
    # ------------------------------------------------------------------

    def get_beta_drift_summary(
        self, kalman_result: WalkForwardResult
    ) -> pd.DataFrame:
        """
        Summarise beta drift rates across all pairs and folds.

        Returns a DataFrame with columns: pair, fold_idx, beta_drift_rate_monthly,
        n_trades, sharpe (pair-level metrics are not available at portfolio level —
        this returns fold-level drift rates aggregated per pair).
        """
        rows = []
        for fold in kalman_result.fold_results:
            for pair_name, drift_rate in fold.beta_drift_rates.items():
                rows.append({
                    "pair": pair_name,
                    "fold_idx": fold.fold_idx,
                    "beta_drift_rate_monthly": drift_rate,
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Statistical comparison between branches
    # ------------------------------------------------------------------

    @staticmethod
    def compare_branches(
        result_a: WalkForwardResult,
        result_b: WalkForwardResult,
    ) -> dict:
        """
        Compare two branches using paired Wilcoxon signed-rank test on fold Sharpes.

        Parameters
        ----------
        result_a, result_b : WalkForwardResult
            Must have the same number of folds (same fold dates).

        Returns
        -------
        dict with keys: sharpe_a, sharpe_b, sharpe_delta, wilcoxon_stat,
        wilcoxon_pvalue, n_folds, direction.
        """
        from scipy.stats import wilcoxon

        sharpes_a = result_a.fold_sharpes()
        sharpes_b = result_b.fold_sharpes()

        n = min(len(sharpes_a), len(sharpes_b))
        sharpes_a = sharpes_a[:n]
        sharpes_b = sharpes_b[:n]

        deltas = [b - a for a, b in zip(sharpes_a, sharpes_b)]

        if len(deltas) < 4 or all(d == 0 for d in deltas):
            stat, pvalue = float("nan"), float("nan")
        else:
            try:
                stat, pvalue = wilcoxon(deltas, alternative="two-sided")
                stat, pvalue = float(stat), float(pvalue)
            except Exception:
                stat, pvalue = float("nan"), float("nan")

        return {
            "branch_a": result_a.branch,
            "branch_b": result_b.branch,
            "mean_sharpe_a": float(np.mean(sharpes_a)),
            "mean_sharpe_b": float(np.mean(sharpes_b)),
            "mean_sharpe_delta": float(np.mean(deltas)),
            "std_sharpe_delta": float(np.std(deltas)),
            "wilcoxon_stat": stat,
            "wilcoxon_pvalue": pvalue,
            "n_folds": n,
            "direction": "B > A" if np.mean(deltas) > 0 else "A >= B",
        }
