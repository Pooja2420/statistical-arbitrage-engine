"""
Publication-quality figure generators for the QME 2026 paper.

Figures
-------
Figure 1  — Pooled OOS equity curves: OLS vs Kalman (vs Kalman+HMM once ready)
Figure 2  — Bootstrap Sharpe distributions: Branch A vs Branch B side-by-side
Figure 3  — Sharpe improvement vs β-drift quartile (conditional characterisation)
Figure 4  — HMM regime state overlay (generated in Week 3)

All figures are returned as plotly Figure objects and can be saved as
HTML (interactive) or PNG/PDF (for LaTeX inclusion via kaleido).
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.research.walk_forward import WalkForwardResult
from src.risk.risk_manager import bootstrap_sharpe_ci, _sharpe_from_returns

# Colour palette — consistent across all figures
COLOURS = {
    "ols":        "#6b7280",   # grey
    "kalman":     "#2563eb",   # blue
    "kalman_hmm": "#16a34a",   # green
    "benchmark":  "#9ca3af",   # light grey dashed
    "ci_fill":    "rgba(37,99,235,0.15)",
    "positive":   "#16a34a",
    "negative":   "#dc2626",
}

BRANCH_LABELS = {
    "ols":        "OLS (Static)",
    "kalman":     "Kalman (Dynamic)",
    "kalman_hmm": "Kalman + HMM",
}


# ---------------------------------------------------------------------------
# Figure 1: Pooled OOS equity curves
# ---------------------------------------------------------------------------


def figure1_equity_curves(
    results: Dict[str, WalkForwardResult],
    initial_capital: float = 1_000_000.0,
    title: str = "Figure 1 — Pooled OOS Equity Curves: OLS vs Kalman",
) -> go.Figure:
    """
    Plot normalised equity curves for each branch, constructed by
    concatenating fold-level OOS equity curves.

    Each curve is indexed to 100 at the start of the first fold's OOS window
    so branches are directly comparable regardless of capital base.

    Parameters
    ----------
    results : dict  {branch: WalkForwardResult}
    initial_capital : float
    title : str

    Returns
    -------
    plotly Figure
    """
    fig = go.Figure()

    for branch, result in results.items():
        # Concatenate per-fold equity curves
        equity_parts = []
        for fold in result.fold_results:
            eq = fold.metrics.equity_curve
            if eq is not None and len(eq) > 0:
                equity_parts.append(eq)

        if not equity_parts:
            continue

        full_equity = pd.concat(equity_parts).sort_index()
        # Remove duplicate dates at fold boundaries (keep last)
        full_equity = full_equity[~full_equity.index.duplicated(keep="last")]

        # Normalise to 100 at start
        normalised = full_equity / full_equity.iloc[0] * 100

        colour = COLOURS.get(branch, "#374151")
        label = BRANCH_LABELS.get(branch, branch.upper())
        dash = "dot" if branch == "ols" else "solid"

        fig.add_trace(go.Scatter(
            x=normalised.index,
            y=normalised.values,
            name=label,
            line=dict(color=colour, width=2, dash=dash),
            hovertemplate=f"<b>{label}</b><br>Date: %{{x|%b %Y}}<br>NAV: %{{y:.1f}}<extra></extra>",
        ))

    # Add regime shading: COVID crash, Rate-hike cycle
    regime_bands = [
        ("2020-02-19", "2020-03-23", "rgba(220,38,38,0.08)", "COVID Crash"),
        ("2022-01-03", "2022-10-13", "rgba(245,158,11,0.08)", "Rate-Hike Cycle"),
    ]
    for start, end, colour, label in regime_bands:
        fig.add_vrect(
            x0=start, x1=end,
            fillcolor=colour, opacity=1.0, layer="below", line_width=0,
            annotation_text=label, annotation_position="top left",
            annotation_font_size=10, annotation_font_color="grey",
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Date",
        yaxis_title="Normalised NAV (base = 100)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
        height=450,
        margin=dict(l=60, r=20, t=60, b=80),
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Bootstrap Sharpe distributions
# ---------------------------------------------------------------------------


def figure2_bootstrap_sharpe(
    results: Dict[str, WalkForwardResult],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    title: str = "Figure 2 — Bootstrap Sharpe Ratio Distributions",
) -> go.Figure:
    """
    Side-by-side violin/KDE plot of bootstrap Sharpe distributions for each branch.
    Vertical lines show point estimates and CI bounds.

    Parameters
    ----------
    results : dict  {branch: WalkForwardResult}
    n_bootstrap : int
    confidence : float

    Returns
    -------
    plotly Figure
    """
    fig = go.Figure()

    rng = np.random.default_rng(42)

    boot_data: Dict[str, np.ndarray] = {}
    boot_results = {}

    for branch, result in results.items():
        daily_returns = result.pooled_daily_returns
        if len(daily_returns) < 10:
            continue

        arr = daily_returns.dropna().values
        boot_sharpes = np.array([
            _sharpe_from_returns(rng.choice(arr, size=len(arr), replace=True))
            for _ in range(n_bootstrap)
        ])
        boot_data[branch] = boot_sharpes
        boot_results[branch] = bootstrap_sharpe_ci(
            daily_returns, n_bootstrap=n_bootstrap, confidence=confidence, random_seed=42
        )

    for branch, boot_sharpes in boot_data.items():
        colour = COLOURS.get(branch, "#374151")
        label = BRANCH_LABELS.get(branch, branch.upper())
        br = boot_results[branch]

        fig.add_trace(go.Violin(
            y=boot_sharpes,
            name=label,
            box_visible=True,
            meanline_visible=True,
            fillcolor=colour.replace(")", ",0.25)").replace("rgb", "rgba") if "rgb" in colour else colour,
            line_color=colour,
            opacity=0.8,
        ))

        # CI annotation
        fig.add_annotation(
            x=label,
            y=br.ci_upper + 0.1,
            text=f"CI [{br.ci_lower:.2f}, {br.ci_upper:.2f}]",
            showarrow=False,
            font=dict(size=9, color=colour),
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        yaxis_title="Annualised Sharpe Ratio",
        template="plotly_white",
        showlegend=True,
        height=450,
        violinmode="group",
        margin=dict(l=60, r=20, t=60, b=60),
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey", opacity=0.5)
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Sharpe improvement vs β-drift quartile
# ---------------------------------------------------------------------------


def figure3_beta_drift_quartile(
    table3_df: pd.DataFrame,
    title: str = "Figure 3 — Sharpe Improvement by β-Drift Rate Quartile",
) -> go.Figure:
    """
    Bar chart showing mean Sharpe improvement (Kalman − OLS) per β-drift
    rate quartile.  Demonstrates that adaptive estimation provides larger
    gains for pairs with fast-moving hedge ratios.

    Parameters
    ----------
    table3_df : pd.DataFrame
        Output of build_table3_beta_drift().

    Returns
    -------
    plotly Figure
    """
    if table3_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
        return fig

    quartile_col = "Quartile" if "Quartile" in table3_df.columns else table3_df.columns[0]
    improvement_col = "Sharpe Improvement" if "Sharpe Improvement" in table3_df.columns else table3_df.columns[-1]
    ols_col = "Mean Sharpe (OLS)" if "Mean Sharpe (OLS)" in table3_df.columns else None
    kal_col = "Mean Sharpe (Kalman)" if "Mean Sharpe (Kalman)" in table3_df.columns else None

    colours = [
        COLOURS["negative"] if v < 0 else COLOURS["positive"]
        for v in table3_df[improvement_col]
    ]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Sharpe Improvement (Kalman − OLS)", "Absolute Sharpe by Quartile"),
        horizontal_spacing=0.12,
    )

    # Left: improvement bar chart
    fig.add_trace(go.Bar(
        x=table3_df[quartile_col].astype(str),
        y=table3_df[improvement_col],
        marker_color=colours,
        name="Sharpe Δ",
        text=[f"+{v:.3f}" if v >= 0 else f"{v:.3f}" for v in table3_df[improvement_col]],
        textposition="outside",
    ), row=1, col=1)

    fig.add_hline(y=0, line_dash="dash", line_color="grey", row=1, col=1)

    # Right: grouped bars for OLS and Kalman absolute Sharpe
    if ols_col and kal_col:
        quartiles = table3_df[quartile_col].astype(str).tolist()
        fig.add_trace(go.Bar(
            x=quartiles, y=table3_df[ols_col],
            name="OLS",
            marker_color=COLOURS["ols"],
            opacity=0.8,
        ), row=1, col=2)
        fig.add_trace(go.Bar(
            x=quartiles, y=table3_df[kal_col],
            name="Kalman",
            marker_color=COLOURS["kalman"],
            opacity=0.8,
        ), row=1, col=2)

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        template="plotly_white",
        barmode="group",
        showlegend=True,
        height=420,
        margin=dict(l=60, r=20, t=80, b=60),
        annotations=[
            dict(
                x=0.5, y=-0.12,
                xref="paper", yref="paper",
                text="Q1 = slowest β-drift  ·  Q4 = fastest β-drift",
                showarrow=False, font=dict(size=10, color="grey"),
            )
        ],
    )
    fig.update_xaxes(title_text="β-Drift Quartile", row=1, col=1)
    fig.update_xaxes(title_text="β-Drift Quartile", row=1, col=2)
    fig.update_yaxes(title_text="Sharpe Improvement", row=1, col=1)
    fig.update_yaxes(title_text="Annualised Sharpe", row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Figure 1b: Drawdown comparison
# ---------------------------------------------------------------------------


def figure1b_drawdown_comparison(
    results: Dict[str, WalkForwardResult],
    title: str = "Figure 1b — Pooled OOS Drawdown: OLS vs Kalman",
) -> go.Figure:
    """Drawdown area charts for each branch, stacked vertically."""
    n_branches = len(results)
    if n_branches == 0:
        return go.Figure()

    fig = make_subplots(
        rows=n_branches, cols=1,
        shared_xaxes=True,
        subplot_titles=[BRANCH_LABELS.get(b, b.upper()) for b in results],
        vertical_spacing=0.06,
    )

    for row_idx, (branch, result) in enumerate(results.items(), start=1):
        daily_returns_parts = [
            fold.metrics.daily_returns
            for fold in result.fold_results
            if fold.metrics.n_trades > 0
        ]
        if not daily_returns_parts:
            continue
        returns = pd.concat(daily_returns_parts).sort_index()
        returns = returns[~returns.index.duplicated(keep="last")]

        cumulative = (1 + returns).cumprod()
        rolling_peak = cumulative.cummax()
        drawdown = (cumulative - rolling_peak) / rolling_peak * 100

        colour = COLOURS.get(branch, "#374151")
        fill_colour = colour.replace(")", ",0.2)").replace("rgb", "rgba") if "rgb" in colour else "rgba(220,38,38,0.2)"

        fig.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            fill="tozeroy",
            fillcolor=fill_colour,
            line=dict(color=colour, width=1),
            name=BRANCH_LABELS.get(branch, branch.upper()),
            showlegend=(row_idx == 1),
        ), row=row_idx, col=1)

        fig.update_yaxes(title_text="Drawdown (%)", row=row_idx, col=1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        template="plotly_white",
        height=200 * n_branches + 80,
        margin=dict(l=60, r=20, t=60, b=40),
    )
    fig.update_xaxes(title_text="Date", row=n_branches, col=1)
    return fig


# ---------------------------------------------------------------------------
# Figure 4: HMM regime state overlay
# ---------------------------------------------------------------------------


def figure4_hmm_regime_overlay(
    spread: pd.Series,
    regime_states: pd.Series,
    zscore: pd.Series,
    signals: pd.Series,
    pair_name: str = "Pair",
    calm_state: int = 0,
    title: str = "Figure 4 — HMM Regime State Overlay",
) -> "go.Figure":
    """
    Three-panel figure for a representative pair:
    Panel 1 — Spread with regime shading (turbulent = red, calm = white)
    Panel 2 — Z-score with entry/exit bands and regime shading
    Panel 3 — Regime state bar (0 = calm, 1 = turbulent)

    Parameters
    ----------
    spread : pd.Series       Raw spread log(A) − β·log(B)
    regime_states : pd.Series  Integer states {0, 1}
    zscore : pd.Series       Normalised spread
    signals : pd.Series      Filtered signals {-1, 0, +1}
    pair_name : str
    calm_state : int         Which integer label is the calm state
    title : str

    Returns
    -------
    plotly Figure
    """
    turbulent_state = 1 - calm_state

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            f"{pair_name} — Spread",
            "Z-Score (filtered signals shown)",
            "HMM Regime State  (red = turbulent, entries suppressed)",
        ),
        vertical_spacing=0.06,
        row_heights=[0.38, 0.38, 0.24],
    )

    # --- Build turbulent date ranges for shading ---
    turb_mask = (regime_states == turbulent_state)
    # Group consecutive turbulent days into blocks
    blocks = []
    in_block = False
    start = None
    for date, is_turb in turb_mask.items():
        if is_turb and not in_block:
            start = date
            in_block = True
        elif not is_turb and in_block:
            blocks.append((start, date))
            in_block = False
    if in_block:
        blocks.append((start, turb_mask.index[-1]))

    # --- Panel 1: Spread ---
    fig.add_trace(go.Scatter(
        x=spread.index, y=spread.values,
        name="Spread", line=dict(color="#6366f1", width=1.5),
        showlegend=True,
    ), row=1, col=1)

    for (s, e) in blocks:
        fig.add_vrect(x0=s, x1=e, fillcolor="rgba(220,38,38,0.12)",
                      layer="below", line_width=0, row=1, col=1)

    # --- Panel 2: Z-score ---
    fig.add_trace(go.Scatter(
        x=zscore.index, y=zscore.values,
        name="Z-Score", line=dict(color="#0ea5e9", width=1.5),
        showlegend=True,
    ), row=2, col=1)

    for z_line, colour, label in [
        (2.0, "rgba(220,38,38,0.4)", "+2σ entry"),
        (-2.0, "rgba(220,38,38,0.4)", "-2σ entry"),
        (0.5, "rgba(34,197,94,0.4)", "+0.5σ exit"),
        (-0.5, "rgba(34,197,94,0.4)", "-0.5σ exit"),
    ]:
        fig.add_hline(y=z_line, line_dash="dot", line_color=colour,
                      annotation_text=label, annotation_font_size=9, row=2, col=1)

    # Suppressed entry markers (days where HMM blocked a signal)
    for date, state in regime_states.items():
        if state == turbulent_state and date in zscore.index:
            z = zscore.loc[date]
            if abs(z) > 1.8 and not np.isnan(z):
                fig.add_trace(go.Scatter(
                    x=[date], y=[z],
                    mode="markers",
                    marker=dict(symbol="x", size=7, color="#dc2626", opacity=0.7),
                    name="Entry suppressed",
                    showlegend=False,
                ), row=2, col=1)

    for (s, e) in blocks:
        fig.add_vrect(x0=s, x1=e, fillcolor="rgba(220,38,38,0.12)",
                      layer="below", line_width=0, row=2, col=1)

    # --- Panel 3: Regime state bar ---
    fig.add_trace(go.Bar(
        x=regime_states.index,
        y=regime_states.values,
        marker_color=[
            "rgba(220,38,38,0.7)" if s == turbulent_state else "rgba(34,197,94,0.4)"
            for s in regime_states.values
        ],
        name="Regime State",
        showlegend=False,
    ), row=3, col=1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        template="plotly_white",
        hovermode="x unified",
        height=650,
        margin=dict(l=60, r=20, t=80, b=40),
        legend=dict(orientation="h", y=-0.06),
    )
    fig.update_yaxes(title_text="Spread", row=1, col=1)
    fig.update_yaxes(title_text="Z-Score", row=2, col=1)
    fig.update_yaxes(title_text="State", tickvals=[0, 1],
                     ticktext=["Calm", "Turbulent"], row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)

    return fig


def figure4_from_fold(
    kalman_hmm_result: "WalkForwardResult",
    prices: pd.DataFrame,
    fold_idx: int = 1,
) -> "go.Figure":
    """
    Convenience wrapper: reconstruct Figure 4 for a specific fold using
    stored regime summaries and recomputed spread/z-score.

    Picks the pair with the highest OOS turbulent% from fold_idx.
    """
    from src.research.walk_forward import WalkForwardResult
    from src.signals.kalman_filter import KalmanFilterHedge, MeanReversionSignal
    from src.signals.hmm_regime import PairHMMRegime, build_hmm_features
    from src.signals.cointegration import compute_spread

    fold = next(
        (f for f in kalman_hmm_result.fold_results if f.fold_idx == fold_idx), None
    )
    if fold is None or not fold.regime_summaries:
        fig = go.Figure()
        fig.add_annotation(text=f"No regime data for fold {fold_idx}",
                           xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    # Pick the pair with the most turbulent OOS days
    best = max(fold.regime_summaries, key=lambda d: d.get("oos_turbulent_days", 0))
    pair_name = best.get("pair", "")
    if "/" not in pair_name:
        return go.Figure()

    ta, tb = pair_name.split("/")
    if ta not in prices.columns or tb not in prices.columns:
        return go.Figure()

    train_prices = prices.loc[fold.train_start: fold.train_end]
    test_prices = prices.loc[fold.test_start: fold.test_end]

    # Refit Kalman + HMM for this pair (same logic as _run_pair_kalman_hmm)
    kf = KalmanFilterHedge(delta=1e-4, zscore_window=30)
    train_out = kf.fit(train_prices[ta], train_prices[tb])
    final_beta = float(train_out["beta"].iloc[-1])
    final_P = float(train_out["variance"].iloc[-1])
    log_a_tr = np.log(train_prices[ta].values)
    log_b_tr = np.log(train_prices[tb].values)
    R = max(float(np.var(log_a_tr - final_beta * log_b_tr)), 1e-4)

    log_a_ts = np.log(test_prices[ta].values)
    log_b_ts = np.log(test_prices[tb].values)
    n_test = len(log_a_ts)
    betas_test = np.empty(n_test)
    beta, P = final_beta, final_P
    for t in range(n_test):
        beta, P = kf.online_update(beta, P, log_b_ts[t], log_a_ts[t], R)
        betas_test[t] = beta

    test_spread = pd.Series(log_a_ts - betas_test * log_b_ts, index=test_prices.index)
    roll_mean = test_spread.rolling(30, min_periods=5).mean()
    roll_std = test_spread.rolling(30, min_periods=5).std()
    zscore = (test_spread - roll_mean) / roll_std.replace(0, np.nan)

    train_spread = pd.Series(
        log_a_tr - train_out["beta"].values * log_b_tr, index=train_prices.index
    )
    hmm = PairHMMRegime(n_states=2, n_iter=100, random_state=42)
    fit_result = hmm.fit(train_spread)
    oos_states = hmm.predict_states(test_spread)

    signal_input = pd.DataFrame({"zscore": zscore})
    raw_signals = MeanReversionSignal(entry_z=2.0, exit_z=0.5, stop_z=3.5).generate(signal_input)
    filtered_signals = hmm.filter_signals(raw_signals, test_spread)

    return figure4_hmm_regime_overlay(
        spread=test_spread,
        regime_states=oos_states,
        zscore=zscore,
        signals=filtered_signals,
        pair_name=pair_name,
        calm_state=fit_result.calm_state,
        title=f"Figure 4 — HMM Regime State Overlay: {pair_name} (Fold {fold_idx})",
    )


# ---------------------------------------------------------------------------
# Save all figures
# ---------------------------------------------------------------------------


def save_figures(
    results: Dict[str, WalkForwardResult],
    table3_df: pd.DataFrame,
    output_dir: str = "results/figures",
    formats: List[str] = None,
    n_bootstrap: int = 1000,
    prices: Optional[pd.DataFrame] = None,
    sensitivity_output: Optional[dict] = None,
) -> Dict[str, str]:
    """
    Generate and save Figures 1–4 (+ 1b + Appendix B) to disk.

    Parameters
    ----------
    results : dict  {branch: WalkForwardResult}
    table3_df : pd.DataFrame  Output of build_table3_beta_drift()
    output_dir : str
    formats : list of str  e.g. ['html', 'png']  (default: ['html'])
    n_bootstrap : int
    prices : pd.DataFrame, optional
        Required for Figure 4 reconstruction.
    sensitivity_output : dict, optional
        Output of run_delta_sensitivity(); required for Appendix B figure.

    Returns
    -------
    dict mapping figure name → saved file path
    """
    from pathlib import Path
    from src.research.sensitivity_analysis import plot_sensitivity_sharpe

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if formats is None:
        formats = ["html"]

    figures = {
        "figure1_equity_curves": figure1_equity_curves(results),
        "figure1b_drawdown": figure1b_drawdown_comparison(results),
        "figure2_bootstrap_sharpe": figure2_bootstrap_sharpe(results, n_bootstrap=n_bootstrap),
        "figure3_beta_drift": figure3_beta_drift_quartile(table3_df),
    }

    # Figure 4: HMM overlay (requires kalman_hmm results + raw prices)
    if "kalman_hmm" in results and prices is not None:
        try:
            fig4 = figure4_from_fold(results["kalman_hmm"], prices, fold_idx=1)
            figures["figure4_hmm_regime"] = fig4
        except Exception as exc:
            print(f"Warning: Figure 4 generation failed — {exc}")

    # Appendix B: δ sensitivity chart
    if sensitivity_output is not None:
        try:
            figures["appendix_b_delta_sensitivity"] = plot_sensitivity_sharpe(sensitivity_output)
        except Exception as exc:
            print(f"Warning: Appendix B figure failed — {exc}")

    saved = {}
    for name, fig in figures.items():
        for fmt in formats:
            path = str(out / f"{name}.{fmt}")
            if fmt == "html":
                fig.write_html(path)
            elif fmt in ("png", "pdf", "svg"):
                try:
                    fig.write_image(path)
                except Exception as e:
                    print(f"Warning: could not save {name}.{fmt} — {e}")
                    continue
            saved[f"{name}.{fmt}"] = path

    return saved
