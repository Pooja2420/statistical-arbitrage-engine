"""Tests for walk-forward CV, bootstrap CI, and survivorship bias audit."""

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestConfig
from src.research.walk_forward import WalkForwardCV, WalkForwardResult, FoldResult
from src.research.survivorship_bias import SurvivorshipBiasAudit
from src.risk.risk_manager import bootstrap_sharpe_ci, bootstrap_sharpe_comparison, BootstrapResult

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(99)
N_DAYS = 800   # ~3 years of trading days


def _make_cointegrated_pair(n: int = N_DAYS, beta: float = 1.2, seed: int = 0):
    """Return a strongly cointegrated pair of price series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n)
    common = np.cumsum(rng.normal(0, 0.01, n))
    log_b = 5.0 + common + rng.normal(0, 0.003, n)
    log_a = 4.8 + beta * common + rng.normal(0, 0.003, n)
    prices = pd.DataFrame(
        {"A": np.exp(log_a), "B": np.exp(log_b)},
        index=dates,
    )
    return prices


@pytest.fixture
def two_pair_prices() -> pd.DataFrame:
    """Small 2-pair (4-ticker) price universe with 800 days."""
    p1 = _make_cointegrated_pair(N_DAYS, beta=1.2, seed=1)
    p2 = _make_cointegrated_pair(N_DAYS, beta=0.9, seed=2)
    p2.columns = ["C", "D"]
    return pd.concat([p1, p2], axis=1)


# ---------------------------------------------------------------------------
# Walk-forward fold date generation
# ---------------------------------------------------------------------------


class TestGetFoldDates:
    def test_basic_fold_count(self, two_pair_prices):
        wf = WalkForwardCV(train_days=252, test_days=126, step_days=63)
        folds = wf.get_fold_dates(two_pair_prices.index)
        # With N_DAYS=800, train=252, test=126, step=63:
        # folds start at positions 0, 63, 126, ... until i+252+126 <= 800
        # → (800 - 252 - 126) / 63 + 1 ≈ 7 folds
        assert len(folds) >= 4
        assert len(folds) <= 15

    def test_no_overlap_in_test_windows_with_step_equals_test(self, two_pair_prices):
        """When step_days == test_days, test windows should not overlap."""
        wf = WalkForwardCV(train_days=252, test_days=126, step_days=126)
        folds = wf.get_fold_dates(two_pair_prices.index)
        for i in range(len(folds) - 1):
            _, _, _, test_end_i = folds[i]
            _, _, test_start_next, _ = folds[i + 1]
            # Next test window starts after this test window ends
            assert test_start_next > test_end_i

    def test_fold_structure(self, two_pair_prices):
        wf = WalkForwardCV(train_days=252, test_days=126, step_days=63)
        folds = wf.get_fold_dates(two_pair_prices.index)
        for train_start, train_end, test_start, test_end in folds:
            assert train_start < train_end
            assert train_end < test_start
            assert test_start <= test_end

    def test_train_window_length(self, two_pair_prices):
        wf = WalkForwardCV(train_days=252, test_days=126, step_days=63)
        folds = wf.get_fold_dates(two_pair_prices.index)
        idx = two_pair_prices.index
        for train_start, train_end, _, _ in folds:
            n_train = len(idx[(idx >= train_start) & (idx <= train_end)])
            assert n_train == 252

    def test_too_short_index_returns_empty(self):
        wf = WalkForwardCV(train_days=252, test_days=126, step_days=63)
        short_idx = pd.bdate_range("2021-01-04", periods=100)
        folds = wf.get_fold_dates(short_idx)
        assert folds == []


# ---------------------------------------------------------------------------
# Walk-forward result containers
# ---------------------------------------------------------------------------


class TestWalkForwardResult:
    def _make_result(self, branch: str = "ols") -> WalkForwardResult:
        from src.backtesting.engine import PerformanceMetrics
        result = WalkForwardResult(branch=branch)
        dates = pd.bdate_range("2021-01-04", periods=126)
        for i in range(3):
            eq = pd.Series(1_000_000.0 * (1 + 0.001 * i), index=dates)
            ret = pd.Series(0.001 * (i + 1), index=dates)
            pm = PerformanceMetrics(
                total_return=0.05 * (i + 1),
                annualised_return=0.10 * (i + 1),
                sharpe_ratio=1.0 + 0.1 * i,
                sortino_ratio=1.5 + 0.1 * i,
                max_drawdown=-0.05 - 0.01 * i,
                win_rate=0.6,
                profit_factor=1.5,
                avg_holding_days=15,
                n_trades=10 + i,
                equity_curve=eq,
                daily_returns=ret,
                trades=[],
            )
            result.fold_results.append(FoldResult(
                fold_idx=i + 1,
                train_start=pd.Timestamp("2020-01-02"),
                train_end=pd.Timestamp("2020-12-31"),
                test_start=pd.Timestamp("2021-01-04"),
                test_end=pd.Timestamp("2021-06-30"),
                branch=branch,
                n_pairs_selected=3,
                metrics=pm,
            ))
        return result

    def test_n_folds(self):
        r = self._make_result()
        assert r.n_folds == 3

    def test_total_trades(self):
        r = self._make_result()
        assert r.total_trades == 10 + 11 + 12

    def test_fold_sharpes_length(self):
        r = self._make_result()
        assert len(r.fold_sharpes()) == 3

    def test_aggregate_stats_keys(self):
        r = self._make_result()
        stats = r.aggregate_stats()
        assert "mean_sharpe" in stats
        assert "std_sharpe" in stats
        assert "total_trades" in stats
        assert stats["n_folds"] == 3

    def test_summary_dataframe_shape(self):
        r = self._make_result()
        df = r.summary_dataframe()
        assert len(df) == 3
        assert "sharpe_ratio" in df.columns


# ---------------------------------------------------------------------------
# Bootstrap Sharpe CI
# ---------------------------------------------------------------------------


class TestBootstrapSharpeCI:
    def _normal_returns(self, n: int = 200, sharpe_annual: float = 1.5) -> np.ndarray:
        """Daily returns with a known annualised Sharpe ratio."""
        daily_mean = sharpe_annual / np.sqrt(252)
        daily_std = 1.0 / np.sqrt(252)  # vol normalised so mean/std = sharpe/sqrt(252)
        # Adjust: mean = sharpe * std * (1/sqrt(252)) but keep std reasonable
        daily_std_actual = 0.01
        daily_mean_actual = sharpe_annual * daily_std_actual / np.sqrt(252)
        rng = np.random.default_rng(42)
        return rng.normal(daily_mean_actual, daily_std_actual, n)

    def test_returns_bootstrap_result_type(self):
        arr = self._normal_returns(300)
        result = bootstrap_sharpe_ci(arr, n_bootstrap=200)
        assert isinstance(result, BootstrapResult)

    def test_ci_contains_point_estimate(self):
        arr = self._normal_returns(300)
        result = bootstrap_sharpe_ci(arr, n_bootstrap=500, confidence=0.95)
        assert result.ci_lower <= result.point_estimate <= result.ci_upper

    def test_ci_width_decreases_with_more_data(self):
        arr_small = self._normal_returns(50)
        arr_large = self._normal_returns(500)
        r_small = bootstrap_sharpe_ci(arr_small, n_bootstrap=500)
        r_large = bootstrap_sharpe_ci(arr_large, n_bootstrap=500)
        width_small = r_small.ci_upper - r_small.ci_lower
        width_large = r_large.ci_upper - r_large.ci_lower
        assert width_large < width_small

    def test_higher_confidence_gives_wider_ci(self):
        arr = self._normal_returns(200)
        r90 = bootstrap_sharpe_ci(arr, confidence=0.90, n_bootstrap=500)
        r99 = bootstrap_sharpe_ci(arr, confidence=0.99, n_bootstrap=500)
        assert (r99.ci_upper - r99.ci_lower) >= (r90.ci_upper - r90.ci_lower)

    def test_accepts_pandas_series(self):
        arr = pd.Series(self._normal_returns(200))
        result = bootstrap_sharpe_ci(arr, n_bootstrap=200)
        assert not np.isnan(result.point_estimate)

    def test_insufficient_data_returns_nan_ci(self):
        result = bootstrap_sharpe_ci(np.array([0.01, 0.02, -0.01]), n_bootstrap=100)
        assert result.method == "insufficient_data"
        assert np.isnan(result.ci_lower)

    def test_small_n_falls_back_to_percentile(self):
        arr = self._normal_returns(15)  # < 20 → percentile fallback
        result = bootstrap_sharpe_ci(arr, n_bootstrap=200)
        assert result.method == "percentile"

    def test_bca_used_for_large_n(self):
        arr = self._normal_returns(200)
        result = bootstrap_sharpe_ci(arr, n_bootstrap=200)
        assert result.method == "BCa"

    def test_to_dict_keys(self):
        arr = self._normal_returns(100)
        result = bootstrap_sharpe_ci(arr, n_bootstrap=100)
        d = result.to_dict()
        assert "sharpe" in d
        assert "ci_lower" in d
        assert "ci_upper" in d
        assert "ci_width" in d

    def test_zero_return_series(self):
        arr = np.zeros(100)
        result = bootstrap_sharpe_ci(arr, n_bootstrap=100)
        assert result.point_estimate == 0.0


class TestBootstrapSharpeComparison:
    def test_comparison_output_keys(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0.0005, 0.01, 200)
        b = rng.normal(0.0008, 0.01, 200)
        out = bootstrap_sharpe_comparison(a, b, n_bootstrap=200)
        for key in ["sharpe_a", "sharpe_b", "delta_sharpe", "ci_lower_delta",
                    "ci_upper_delta", "p_value_one_sided", "p_value_two_sided"]:
            assert key in out

    def test_better_strategy_has_positive_delta(self):
        rng = np.random.default_rng(2)
        a = rng.normal(0.0002, 0.01, 500)
        b = rng.normal(0.0010, 0.01, 500)  # clearly better
        out = bootstrap_sharpe_comparison(a, b, n_bootstrap=500)
        assert out["delta_sharpe"] > 0

    def test_p_value_in_range(self):
        rng = np.random.default_rng(3)
        a = rng.normal(0.0005, 0.01, 200)
        b = rng.normal(0.0005, 0.01, 200)  # same distribution
        out = bootstrap_sharpe_comparison(a, b, n_bootstrap=300)
        assert 0.0 <= out["p_value_one_sided"] <= 1.0
        assert 0.0 <= out["p_value_two_sided"] <= 1.0


# ---------------------------------------------------------------------------
# Survivorship Bias Audit
# ---------------------------------------------------------------------------


class TestSurvivorshipBiasAudit:
    UNIVERSE = [
        "AAPL", "MSFT", "GOOGL", "META", "NVDA", "TSLA",
        "JPM", "BAC", "V", "MA", "GS", "MS",
        "AMZN", "HD", "NKE", "WMT", "PG", "KO",
        "JNJ", "PFE", "MRK", "DIS", "NFLX",
        "CVX", "XOM", "NEE",
    ]

    def test_returns_audit_result(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        assert result is not None
        assert result.universe == self.UNIVERSE

    def test_tsla_identified_as_late_addition(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        late_tickers = [c.ticker for c in result.late_additions]
        assert "TSLA" in late_tickers

    def test_tsla_not_late_addition_if_start_after_addition(self):
        """If backtest starts after TSLA's addition, it should NOT be flagged."""
        audit = SurvivorshipBiasAudit("2021-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        late_tickers = [c.ticker for c in result.late_additions]
        assert "TSLA" not in late_tickers

    def test_no_late_additions_for_stable_universe(self):
        """Stable large-caps (no TSLA) should have no late additions."""
        stable = [t for t in self.UNIVERSE if t != "TSLA"]
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(stable)
        assert len(result.late_additions) == 0

    def test_meta_flagged_as_rename(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        rename_tickers = [c.ticker for c in result.rename_events]
        assert "META" in rename_tickers

    def test_to_dict_has_expected_keys(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        d = result.to_dict()
        for key in ["universe_size", "n_late_additions", "n_affected_tickers",
                    "bias_direction", "bias_magnitude_estimate"]:
            assert key in d

    def test_n_affected_is_count_of_late_and_removed(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        assert result.n_affected == len(result.late_additions) + len(result.early_removals)

    def test_narrative_is_non_empty_string(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run(self.UNIVERSE)
        assert isinstance(result.narrative, str)
        assert len(result.narrative) > 50

    def test_empty_universe(self):
        audit = SurvivorshipBiasAudit("2020-01-01", "2024-12-31")
        result = audit.run([])
        assert result.n_affected == 0
        assert len(result.late_additions) == 0


# ---------------------------------------------------------------------------
# WalkForwardCV.compare_branches
# ---------------------------------------------------------------------------


class TestCompareBranches:
    def _make_result_with_sharpes(self, branch: str, sharpes: list) -> WalkForwardResult:
        from src.backtesting.engine import PerformanceMetrics
        result = WalkForwardResult(branch=branch)
        dates = pd.bdate_range("2021-01-04", periods=126)
        for i, s in enumerate(sharpes):
            eq = pd.Series(1_000_000.0, index=dates)
            ret = pd.Series(0.001, index=dates)
            pm = PerformanceMetrics(
                total_return=0.05, annualised_return=0.10, sharpe_ratio=s,
                sortino_ratio=1.5, max_drawdown=-0.05, win_rate=0.6,
                profit_factor=1.5, avg_holding_days=15, n_trades=10,
                equity_curve=eq, daily_returns=ret, trades=[],
            )
            result.fold_results.append(FoldResult(
                fold_idx=i + 1,
                train_start=pd.Timestamp("2020-01-02"),
                train_end=pd.Timestamp("2020-12-31"),
                test_start=pd.Timestamp("2021-01-04"),
                test_end=pd.Timestamp("2021-06-30"),
                branch=branch,
                n_pairs_selected=3,
                metrics=pm,
            ))
        return result

    def test_comparison_keys(self):
        r_a = self._make_result_with_sharpes("ols", [0.8, 1.0, 0.9, 0.7, 1.1, 0.6])
        r_b = self._make_result_with_sharpes("kalman", [1.2, 1.4, 1.3, 1.1, 1.5, 1.0])
        out = WalkForwardCV.compare_branches(r_a, r_b)
        for key in ["branch_a", "branch_b", "mean_sharpe_a", "mean_sharpe_b",
                    "mean_sharpe_delta", "wilcoxon_pvalue", "n_folds"]:
            assert key in out

    def test_positive_delta_when_b_better(self):
        r_a = self._make_result_with_sharpes("ols", [0.5] * 6)
        r_b = self._make_result_with_sharpes("kalman", [1.5] * 6)
        out = WalkForwardCV.compare_branches(r_a, r_b)
        assert out["mean_sharpe_delta"] > 0
        assert out["direction"] == "B > A"

    def test_p_value_low_when_consistently_better(self):
        """Wilcoxon p-value should be < 0.05 when B consistently beats A."""
        r_a = self._make_result_with_sharpes("ols",    [0.3, 0.4, 0.2, 0.5, 0.3, 0.4, 0.2, 0.3])
        r_b = self._make_result_with_sharpes("kalman", [1.8, 1.9, 1.7, 2.0, 1.8, 1.9, 1.7, 1.8])
        out = WalkForwardCV.compare_branches(r_a, r_b)
        assert out["wilcoxon_pvalue"] < 0.05
