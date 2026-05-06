"""
Hidden Markov Model regime filter for pairs trading.

Design
------
The core insight: mean-reversion signals degrade when the pair's
cointegration relationship temporarily breaks down (trending regimes,
macro shocks, earnings). Entering trades during these episodes inflates
drawdown without proportionately improving returns.

We model each pair's regime using a 2-state Gaussian HMM fitted on
*pair-specific* features rather than market-wide signals like VIX.
This ensures the regime state reflects the health of *this particular
pair's* mean-reverting relationship, not broad market stress.

Features (all pair-specific)
-----------------------------
1. σ_spread (10-day)   — rolling realised volatility of the spread.
                         High σ → spread is erratic, not mean-reverting.
2. ρ₁ (20-day)         — lag-1 autocorrelation of the spread.
                         The calm (mean-reverting) state is identified
                         primarily by low spread volatility; autocorrelation
                         provides a complementary signal that turbulent states
                         tend to show more erratic (noisier) persistence.
3. ADF p-value (30-day) — rolling ADF test p-value on the spread.
                          High p → cointegration breaking down.

States
------
State 0 : "mean-reverting"  — low σ, negative/low ρ₁, low ADF p
State 1 : "turbulent"       — high σ, high ρ₁, high ADF p
          → suppress new entry signals in this state

Trade management during State 1
--------------------------------
- New entries suppressed (signal forced to 0 if in State 1)
- Existing positions held until normal exit conditions are met
  (no forced liquidation — avoids selling at worst point)
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)

# Minimum number of observations needed to fit HMM reliably
_MIN_HMM_OBS = 60


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _rolling_realised_vol(spread: pd.Series, window: int = 10) -> pd.Series:
    """10-day rolling standard deviation of spread changes."""
    return spread.diff().rolling(window, min_periods=max(3, window // 2)).std()


def _rolling_autocorrelation(spread: pd.Series, window: int = 20, lag: int = 1) -> pd.Series:
    """Rolling lag-1 autocorrelation of the spread."""
    return spread.rolling(window, min_periods=max(5, window // 2)).apply(
        lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 1 else 0.0,
        raw=False,
    )


def _rolling_adf_pvalue(spread: pd.Series, window: int = 30) -> pd.Series:
    """
    Rolling ADF p-value using a fixed window.

    Lower p-value → spread is stationary → pair is cointegrated.
    Higher p-value → unit root not rejected → cointegration breaking down.
    """
    pvalues = []
    arr = spread.values
    n = len(arr)

    for i in range(n):
        if i < window - 1:
            pvalues.append(np.nan)
        else:
            sub = arr[i - window + 1: i + 1]
            try:
                result = adfuller(sub, autolag="AIC", regression="c")
                pvalues.append(float(result[1]))
            except Exception:
                pvalues.append(0.5)  # neutral fallback

    return pd.Series(pvalues, index=spread.index, name="adf_pvalue")


def build_hmm_features(spread: pd.Series) -> pd.DataFrame:
    """
    Construct the 3-feature matrix used to fit and apply the HMM.

    Parameters
    ----------
    spread : pd.Series
        Log-price spread: log(A) − β·log(B)

    Returns
    -------
    pd.DataFrame with columns: realised_vol, autocorr_lag1, adf_pvalue
    All values are forward-filled and remaining NaNs dropped.
    """
    vol = _rolling_realised_vol(spread, window=10)
    acf = _rolling_autocorrelation(spread, window=20, lag=1)
    adf = _rolling_adf_pvalue(spread, window=30)

    features = pd.DataFrame(
        {"realised_vol": vol, "autocorr_lag1": acf, "adf_pvalue": adf},
        index=spread.index,
    )
    features = features.ffill().bfill()
    return features


# ---------------------------------------------------------------------------
# HMM regime detector
# ---------------------------------------------------------------------------


@dataclass
class HMMFitResult:
    """Fitted HMM state and diagnostics for one pair."""

    is_fitted: bool
    state_sequence: pd.Series          # integer states {0, 1} aligned to spread index
    calm_state: int                    # which label (0 or 1) corresponds to calm regime
    turbulent_state: int
    state_means: np.ndarray            # shape (2, n_features)
    state_covars: np.ndarray           # shape (2, n_features, n_features)
    state_occupancy: dict              # {0: fraction, 1: fraction}
    n_obs_train: int
    fallback_used: bool = False        # True if HMM fitting failed and uniform state used


class PairHMMRegime:
    """
    Fits a 2-state Gaussian HMM on pair-specific features and provides
    online regime classification for a new (OOS) spread window.

    Parameters
    ----------
    n_states : int
        Number of HMM states (default 2).
    n_iter : int
        EM iterations for Baum-Welch training (default 100).
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_states: int = 2,
        n_iter: int = 100,
        random_state: int = 42,
    ) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self._model: Optional[GaussianHMM] = None
        self._calm_state: int = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(self, train_spread: pd.Series) -> HMMFitResult:
        """
        Fit the HMM on training-window spread data.

        Parameters
        ----------
        train_spread : pd.Series
            Spread series from the training window (log A − β·log B).

        Returns
        -------
        HMMFitResult
        """
        features = build_hmm_features(train_spread)
        features_clean = features.dropna()

        if len(features_clean) < _MIN_HMM_OBS:
            logger.debug(
                "HMM: insufficient training observations (%d < %d); using fallback.",
                len(features_clean), _MIN_HMM_OBS,
            )
            return self._fallback_result(train_spread)

        X = features_clean.values

        try:
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="diag",
                n_iter=self.n_iter,
                random_state=self.random_state,
                tol=1e-4,
                verbose=False,
            )
            model.fit(X)
            self._model = model

            # Decode train sequence
            states = model.predict(X)
            state_series = pd.Series(states, index=features_clean.index, name="regime_state")

            # Identify which state is "calm" vs "turbulent"
            # Calm state = lower mean realised_vol (feature index 0)
            vol_col_idx = 0
            mean_vol_by_state = {
                s: float(model.means_[s, vol_col_idx]) for s in range(self.n_states)
            }
            self._calm_state = min(mean_vol_by_state, key=mean_vol_by_state.get)
            turbulent_state = 1 - self._calm_state

            occupancy = {
                s: float(np.mean(states == s)) for s in range(self.n_states)
            }

            # Sanity check: if one state captures > 97% of observations,
            # the HMM collapsed — fall back
            if max(occupancy.values()) > 0.97:
                logger.debug("HMM state collapse detected (occupancy > 97%%); using fallback.")
                return self._fallback_result(train_spread)

            return HMMFitResult(
                is_fitted=True,
                state_sequence=state_series,
                calm_state=self._calm_state,
                turbulent_state=turbulent_state,
                state_means=model.means_,
                state_covars=model.covars_,
                state_occupancy=occupancy,
                n_obs_train=len(features_clean),
            )

        except Exception as exc:
            logger.debug("HMM fitting failed: %s; using fallback.", exc)
            return self._fallback_result(train_spread)

    # ------------------------------------------------------------------
    # Inference (OOS)
    # ------------------------------------------------------------------

    def predict_states(self, oos_spread: pd.Series) -> pd.Series:
        """
        Decode HMM states for the OOS spread using Viterbi algorithm.

        Parameters
        ----------
        oos_spread : pd.Series
            Spread series from the test window.

        Returns
        -------
        pd.Series of int {0, 1} (or all-0 if HMM not fitted / fallback).
        """
        if self._model is None:
            return pd.Series(self._calm_state, index=oos_spread.index, name="regime_state")

        features = build_hmm_features(oos_spread)
        features_clean = features.dropna()

        if len(features_clean) < 5:
            return pd.Series(self._calm_state, index=oos_spread.index, name="regime_state")

        try:
            states = self._model.predict(features_clean.values)
            state_series = pd.Series(states, index=features_clean.index, name="regime_state")
            # Reindex to full OOS window; fill gaps with calm state
            return state_series.reindex(oos_spread.index, fill_value=self._calm_state)
        except Exception as exc:
            logger.debug("HMM predict failed: %s; returning calm state.", exc)
            return pd.Series(self._calm_state, index=oos_spread.index, name="regime_state")

    def is_turbulent(self, oos_spread: pd.Series) -> pd.Series:
        """
        Boolean mask: True on days where the regime is turbulent (suppress entries).

        Parameters
        ----------
        oos_spread : pd.Series

        Returns
        -------
        pd.Series of bool, same index as oos_spread.
        """
        states = self.predict_states(oos_spread)
        return (states == (1 - self._calm_state)).rename("is_turbulent")

    # ------------------------------------------------------------------
    # Signal filtering
    # ------------------------------------------------------------------

    def filter_signals(
        self,
        signals: pd.Series,
        oos_spread: pd.Series,
    ) -> pd.Series:
        """
        Suppress new entry signals during turbulent regime states.

        Logic:
        - If the current regime is turbulent AND there is no open position,
          set the signal to 0 (suppress entry).
        - If a position is already open, do NOT force-close it; let the
          normal exit rules (z-score reversion, stop-loss, time limit) act.

        Parameters
        ----------
        signals : pd.Series
            Raw signal series {-1, 0, +1}.
        oos_spread : pd.Series
            Spread series aligned to the same index as signals.

        Returns
        -------
        pd.Series of filtered signals {-1, 0, +1}.
        """
        turbulent = self.is_turbulent(oos_spread)
        turbulent = turbulent.reindex(signals.index, fill_value=False)

        filtered = signals.copy()
        position = 0

        for date in signals.index:
            raw_sig = signals.loc[date]
            is_turb = bool(turbulent.loc[date]) if date in turbulent.index else False

            if position == 0:
                # No open position: suppress entry if turbulent
                if is_turb and raw_sig != 0:
                    filtered.loc[date] = 0
                else:
                    position = raw_sig
            else:
                # Position open: allow exit signal; block new direction flip
                if raw_sig == 0:
                    position = 0
                elif raw_sig == -position and is_turb:
                    # Direction reversal in turbulent regime — suppress
                    filtered.loc[date] = 0
                else:
                    position = raw_sig

        return filtered

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fallback_result(self, spread: pd.Series) -> HMMFitResult:
        """Return a trivial result where every day is assigned to the calm state."""
        state_series = pd.Series(
            self._calm_state, index=spread.index, name="regime_state"
        )
        return HMMFitResult(
            is_fitted=False,
            state_sequence=state_series,
            calm_state=self._calm_state,
            turbulent_state=1 - self._calm_state,
            state_means=np.zeros((2, 3)),
            state_covars=np.eye(3).reshape(1, 3, 3).repeat(2, axis=0),
            state_occupancy={0: 1.0, 1: 0.0},
            n_obs_train=len(spread),
            fallback_used=True,
        )


# ---------------------------------------------------------------------------
# Portfolio-level regime summary
# ---------------------------------------------------------------------------


def summarise_regime_states(
    pair_name: str,
    fit_result: HMMFitResult,
    oos_states: pd.Series,
) -> dict:
    """
    Build a summary dict for reporting regime state diagnostics.

    Useful for verifying that State 1 aligns with known stress episodes
    (March 2020 COVID crash, Oct 2022 Fed pivot, etc.).
    """
    turbulent_state = fit_result.turbulent_state
    n_turbulent = int((oos_states == turbulent_state).sum())
    n_total = len(oos_states)
    turbulent_dates = oos_states.index[oos_states == turbulent_state].tolist()

    return {
        "pair": pair_name,
        "hmm_fitted": fit_result.is_fitted,
        "fallback_used": fit_result.fallback_used,
        "calm_state_label": fit_result.calm_state,
        "turbulent_state_label": turbulent_state,
        "train_occupancy_calm_pct": round(fit_result.state_occupancy.get(fit_result.calm_state, 0) * 100, 1),
        "train_occupancy_turbulent_pct": round(fit_result.state_occupancy.get(turbulent_state, 0) * 100, 1),
        "oos_turbulent_days": n_turbulent,
        "oos_total_days": n_total,
        "oos_turbulent_pct": round(n_turbulent / max(n_total, 1) * 100, 1),
        "suppressed_entry_days": n_turbulent,
    }
