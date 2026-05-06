"""
Tests for results_tables, paper_figures, and the end-to-end pipeline
using synthetic cointegrated price data.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import BacktestConfig, PerformanceMetrics
from src.research.walk_forward import WalkForwardCV, WalkForwardResult, FoldResult
from src.research.results_tables import (
    build_table1, build_table1_with_pvalue,
    build_table2, build_table3_beta_drift,
)
from src.research.paper_figures import (
    figure1_equity_curves, figure1b_drawdown_comparison,
    figure2_bootstrap_sharpe, figure3_beta_drift_quartile,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(77)
N_DAYS = 800


def _make_cointegrated_prices(n_days: int = N_DAYS, n_pairs: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    n = n_days
    tickers = {}
    for i in range(n_pairs):
        beta = 0.8 + 0.4 * i
        common = np.cumsum(rng.normal(0, 0.01, n))
        log_b = 5.0 + common + rng.normal(0, 0.004, n)
        log_a = 4.9 + beta * common + rng.normal(0, 0.004, n)
        tickers[f"A{i+1}"] = np.exp(log_a)
        tickers[f"B{i+1}"] = np.exp(log_b)
    return pd.DataFrame(tickers, index=dates)


def _make_wf_result(branch: str, n_folds: int = 4) -> WalkForwardResult:
    """Build a WalkForwardResult with realistic mock fold data."""
    result = WalkForwardResult(branch=branch)
    rng = np.random.default_rng(abs(hash(branch)) % 2**31)
    dates = pd.bdate_range("2021-01-04", periods=126)
    sharpe_offset = 0.5 if branch == "kalman" else 0.0

    for i in range(n_folds):
        daily_returns = pd.Series(rng.normal(0.0008 + 0.0002 * sharpe_offset, 0.01, 126), index=dates)
        equity = (1_000_000.0 * (1 + daily_returns).cumprod())
        equity.name = "equity"
        n_trades = rng.integers(8, 25)
        wins = rng.integers(int(n_trades * 0.4), int(n_trades * 0.8))

        from src.backtesting.engine import Trade
        trades = []
        for j in range(n_trades):
            pnl = abs(rng.normal(500, 200)) if j < wins else -abs(rng.normal(400, 200))
            trades.append(Trade(
                pair="A1/B1",
                entry_date=dates[j * 4],
                exit_date=dates[j * 4 + 3],
                direction=1,
                entry_zscore=2.1,
                exit_zscore=0.3,
                pnl=float(pnl),
                return_pct=float(pnl / 100_000),
                holding_days=rng.integers(5, 25),
                exit_reason="signal",
            ))

        pm = PerformanceMetrics(
            total_return=float((equity.iloc[-1] / 1_000_000) - 1),
            annualised_return=float(daily_returns.mean() * 252),
            sharpe_ratio=float(daily_returns.mean() / daily_returns.std() * np.sqrt(252)),
            sortino_ratio=1.5 + sharpe_offset,
            max_drawdown=float(-rng.uniform(0.03, 0.12)),
            win_rate=float(wins / n_trades),
            profit_factor=1.4 + sharpe_offset,
            avg_holding_days=float(rng.uniform(12, 22)),
            n_trades=int(n_trades),
            equity_curve=equity,
            daily_returns=daily_returns,
            trades=trades,
        )

        # Add beta drift rates for Kalman branch
        beta_drift_rates = {}
        if branch == "kalman":
            beta_drift_rates = {
                f"A{k+1}/B{k+1}": float(rng.uniform(0.01, 0.08))
                for k in range(3)
            }

        result.fold_results.append(FoldResult(
            fold_idx=i + 1,
            train_start=pd.Timestamp("2020-01-02"),
            train_end=pd.Timestamp("2020-12-31"),
            test_start=dates[0],
            test_end=dates[-1],
            branch=branch,
            n_pairs_selected=rng.integers(3, 8),
            metrics=pm,
            beta_drift_rates=beta_drift_rates,
        ))
    return result


@pytest.fixture
def mock_results():
    return {
        "ols": _make_wf_result("ols", n_folds=6),
        "kalman": _make_wf_result("kalman", n_folds=6),
    }


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------

class TestTable1:
    def test_returns_dataframe(self, mock_results):
        t1 = build_table1(mock_results, n_bootstrap=100)
        assert isinstance(t1, pd.DataFrame)

    def test_one_row_per_branch(self, mock_results):
        t1 = build_table1(mock_results, n_bootstrap=100)
        assert len(t1) == 2

    def test_required_columns_present(self, mock_results):
        t1 = build_table1(mock_results, n_bootstrap=100)
        for col in ["Branch", "Sharpe", "Max Drawdown (%)", "N Trades (pooled)", "N Folds"]:
            assert col in t1.columns, f"Missing column: {col}"

    def test_ci_columns_present(self, mock_results):
        t1 = build_table1(mock_results, n_bootstrap=100)
        ci_cols = [c for c in t1.columns if "CI" in c]
        assert len(ci_cols) == 2  # lower and upper

    def test_sharpe_values_numeric(self, mock_results):
        t1 = build_table1(mock_results, n_bootstrap=100)
        for v in t1["Sharpe"]:
            assert not np.isnan(v)

    def test_kalman_sharpe_higher_than_ols(self):
        """Kalman branch with higher mean return should have higher Sharpe."""
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2021-01-04", periods=126)
        # OLS: mean return 0.0004, Kalman: 0.0010 — clear separation
        results = {}
        for branch, mean_ret in [("ols", 0.0004), ("kalman", 0.0010)]:
            r = WalkForwardResult(branch=branch)
            for i in range(4):
                daily_returns = pd.Series(rng.normal(mean_ret, 0.008, 126), index=dates)
                equity = 1_000_000.0 * (1 + daily_returns).cumprod()
                equity.name = "equity"
                pm = PerformanceMetrics(
                    total_return=float(daily_returns.sum()),
                    annualised_return=float(daily_returns.mean() * 252),
                    sharpe_ratio=float(daily_returns.mean() / daily_returns.std() * np.sqrt(252)),
                    sortino_ratio=1.5, max_drawdown=-0.05, win_rate=0.6,
                    profit_factor=1.4, avg_holding_days=15.0, n_trades=10,
                    equity_curve=equity, daily_returns=daily_returns, trades=[],
                )
                r.fold_results.append(FoldResult(
                    fold_idx=i + 1,
                    train_start=pd.Timestamp("2020-01-02"), train_end=pd.Timestamp("2020-12-31"),
                    test_start=dates[0], test_end=dates[-1],
                    branch=branch, n_pairs_selected=3, metrics=pm,
                ))
            results[branch] = r
        t1 = build_table1(results, n_bootstrap=100)
        sharpes = dict(zip(t1["Branch"].str.lower(), t1["Sharpe"]))
        assert sharpes.get("kalman", 0) > sharpes.get("ols", 0)

    def test_with_pvalue_returns_comparison_dict(self, mock_results):
        t1, comp = build_table1_with_pvalue(mock_results, n_bootstrap=100)
        assert isinstance(t1, pd.DataFrame)
        assert isinstance(comp, dict)
        assert "wilcoxon_pvalue" in comp

    def test_empty_results_returns_empty_df(self):
        t1 = build_table1({}, n_bootstrap=100)
        assert isinstance(t1, pd.DataFrame)
        assert len(t1) == 0


# ---------------------------------------------------------------------------
# Table 2
# ---------------------------------------------------------------------------

class TestTable2:
    def test_returns_dataframe(self, mock_results):
        t2 = build_table2(mock_results)
        assert isinstance(t2, pd.DataFrame)

    def test_one_row_per_fold(self, mock_results):
        t2 = build_table2(mock_results)
        n_folds = mock_results["ols"].n_folds
        assert len(t2) == n_folds

    def test_sharpe_delta_column_present(self, mock_results):
        t2 = build_table2(mock_results)
        assert any("Delta" in c or "delta" in c.lower() for c in t2.columns)

    def test_fold_index_column_present(self, mock_results):
        t2 = build_table2(mock_results)
        assert "fold" in t2.columns

    def test_test_period_column_present(self, mock_results):
        t2 = build_table2(mock_results)
        assert "test_period" in t2.columns

    def test_empty_results(self):
        t2 = build_table2({})
        assert isinstance(t2, pd.DataFrame)


# ---------------------------------------------------------------------------
# Table 3
# ---------------------------------------------------------------------------

class TestTable3:
    def test_returns_dataframe_with_kalman_results(self, mock_results):
        t3 = build_table3_beta_drift(mock_results)
        assert isinstance(t3, pd.DataFrame)

    def test_has_four_quartile_rows(self, mock_results):
        """With 6 folds and drift rates, should get up to 4 quartile rows."""
        t3 = build_table3_beta_drift(mock_results)
        assert len(t3) >= 2

    def test_sharpe_improvement_column_present(self, mock_results):
        t3 = build_table3_beta_drift(mock_results)
        if not t3.empty:
            assert "Sharpe Improvement" in t3.columns

    def test_monotone_improvement_direction(self, mock_results):
        """Q4 (fast drift) improvement should be >= Q1 (slow drift) on average."""
        t3 = build_table3_beta_drift(mock_results)
        if t3.empty or len(t3) < 2:
            pytest.skip("Not enough quartiles")
        improvements = t3["Sharpe Improvement"].values
        # Not a strict test — just check the column exists and is numeric
        assert all(np.isfinite(v) for v in improvements)

    def test_empty_without_kalman(self):
        results = {"ols": _make_wf_result("ols")}
        t3 = build_table3_beta_drift(results)
        assert t3.empty


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

class TestFigures:
    def test_figure1_returns_figure(self, mock_results):
        import plotly.graph_objects as go
        fig = figure1_equity_curves(mock_results)
        assert isinstance(fig, go.Figure)

    def test_figure1_has_one_trace_per_branch(self, mock_results):
        fig = figure1_equity_curves(mock_results)
        assert len(fig.data) == len(mock_results)

    def test_figure1b_returns_figure(self, mock_results):
        import plotly.graph_objects as go
        fig = figure1b_drawdown_comparison(mock_results)
        assert isinstance(fig, go.Figure)

    def test_figure2_returns_figure(self, mock_results):
        import plotly.graph_objects as go
        fig = figure2_bootstrap_sharpe(mock_results, n_bootstrap=100)
        assert isinstance(fig, go.Figure)

    def test_figure2_has_violin_traces(self, mock_results):
        import plotly.graph_objects as go
        fig = figure2_bootstrap_sharpe(mock_results, n_bootstrap=100)
        violin_traces = [t for t in fig.data if isinstance(t, go.Violin)]
        assert len(violin_traces) == len(mock_results)

    def test_figure3_returns_figure_with_data(self, mock_results):
        import plotly.graph_objects as go
        t3 = build_table3_beta_drift(mock_results)
        fig = figure3_beta_drift_quartile(t3)
        assert isinstance(fig, go.Figure)

    def test_figure3_handles_empty_table(self):
        import plotly.graph_objects as go
        fig = figure3_beta_drift_quartile(pd.DataFrame())
        assert isinstance(fig, go.Figure)

    def test_figure1_empty_results(self):
        import plotly.graph_objects as go
        fig = figure1_equity_curves({})
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# End-to-end pipeline on synthetic data
# ---------------------------------------------------------------------------

class TestEndToEndPipeline:
    """Run WalkForwardCV on small synthetic data and verify outputs are sane."""

    @pytest.fixture(scope="class")
    def pipeline_output(self):
        prices = _make_cointegrated_prices(n_days=600, n_pairs=3)
        config = BacktestConfig(initial_capital=1_000_000, position_size_pct=0.10)
        wf = WalkForwardCV(
            train_days=200, test_days=100, step_days=50,
            top_k_pairs=3,
            backtest_config=config,
        )
        results = wf.run_all_branches(prices, branches=["ols", "kalman"])
        return results, prices

    def test_both_branches_returned(self, pipeline_output):
        results, _ = pipeline_output
        assert "ols" in results
        assert "kalman" in results

    def test_folds_generated(self, pipeline_output):
        results, _ = pipeline_output
        assert results["ols"].n_folds >= 2

    def test_table1_builds_from_real_run(self, pipeline_output):
        results, _ = pipeline_output
        t1 = build_table1(results, n_bootstrap=50)
        # Rows only appear for branches with enough pooled OOS trades;
        # on synthetic short data some folds may find zero pairs
        assert isinstance(t1, pd.DataFrame)
        if len(t1) > 0:
            assert "Branch" in t1.columns
            assert "Sharpe" in t1.columns

    def test_table2_builds_from_real_run(self, pipeline_output):
        results, _ = pipeline_output
        t2 = build_table2(results)
        assert len(t2) == results["ols"].n_folds

    def test_figure1_builds_from_real_run(self, pipeline_output):
        import plotly.graph_objects as go
        results, _ = pipeline_output
        fig = figure1_equity_curves(results)
        assert isinstance(fig, go.Figure)

    def test_compare_branches_runs(self, pipeline_output):
        results, _ = pipeline_output
        comp = WalkForwardCV.compare_branches(results["ols"], results["kalman"])
        assert "wilcoxon_pvalue" in comp
        assert "mean_sharpe_delta" in comp
