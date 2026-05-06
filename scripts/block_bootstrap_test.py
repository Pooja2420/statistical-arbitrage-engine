"""
Block-bootstrap permutation test for H1 and H2 (fold-level Wilcoxon robustness check).

Addresses reviewer concern: consecutive folds share ~63 OOS days, inducing positive
serial correlation. Standard Wilcoxon assumes iid pairs; block-bootstrap preserves
the autocorrelation structure by resampling contiguous blocks.

Outputs:
  - results/tables/block_bootstrap_pvalues.csv
  - Prints corrected p-values to stdout for inclusion in Appendix D
"""

import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
TABLE2 = BASE / "results/tables/table2_fold_by_fold.csv"
OUT    = BASE / "results/tables/block_bootstrap_pvalues.csv"

rng = np.random.default_rng(42)
B = 10_000   # bootstrap resamples
# Step=63d, window=126d: fold i and i+1 share ~63/126=50% of OOS data;
# fold i and i+2 share 0%. So only adjacent folds are correlated → block size 2.
# This corresponds to n*=7 effective independent observations.
BLOCK = 2


def wilcoxon_stat(diffs: np.ndarray) -> float:
    """Signed-rank test statistic W (sum of ranks of positive diffs)."""
    n = len(diffs)
    ranks = np.argsort(np.argsort(np.abs(diffs))) + 1
    return float(np.sum(ranks[diffs > 0]))


def block_bootstrap_pvalue(diffs: np.ndarray, block: int, B: int) -> float:
    """
    Two-sided block-bootstrap permutation p-value.

    Under H0, the sign of each difference is exchangeable. We permute signs
    within blocks to preserve within-block correlation, then recompute W.
    """
    n = len(diffs)
    obs_w = wilcoxon_stat(diffs)
    # Center the observed statistic (two-sided)
    null_w = n * (n + 1) / 4  # E[W] under H0

    count = 0
    for _ in range(B):
        # Flip sign of entire contiguous blocks randomly
        signs = np.ones(n)
        i = 0
        while i < n:
            end = min(i + block, n)
            if rng.random() < 0.5:
                signs[i:end] = -1
            i += end - i  # always advance by block
        perm_diffs = diffs * signs
        perm_w = wilcoxon_stat(perm_diffs)
        # Two-sided: count more extreme deviations from null mean
        if abs(perm_w - null_w) >= abs(obs_w - null_w):
            count += 1

    return count / B


def main():
    df = pd.read_csv(TABLE2)
    print("Columns:", df.columns.tolist())

    # Detect sharpe column names specifically
    sharpe_cols = [c for c in df.columns if "sharpe" in c.lower()]
    ols_col    = [c for c in sharpe_cols if "OLS" in c.upper() and "CAP" not in c.upper()
                  and "KALMAN" not in c.upper()][0]
    kalman_col = [c for c in sharpe_cols if "KALMAN" in c.upper() and "HMM" not in c.upper()
                  and "ADAPTIVE" not in c.upper() and "VGATE" not in c.upper()][0]
    hmm_col    = [c for c in sharpe_cols if "HMM" in c.upper()][0]

    print(f"Using columns: OLS={ols_col!r}, Kalman={kalman_col!r}, HMM={hmm_col!r}")

    ols    = df[ols_col].values.astype(float)
    kalman = df[kalman_col].values.astype(float)
    hmm    = df[hmm_col].values.astype(float)

    # H1: Kalman vs OLS (Sharpe differences)
    h1_diffs = kalman - ols
    h1_p_nominal = None  # computed below via scipy if available
    h1_p_block = block_bootstrap_pvalue(h1_diffs, block=BLOCK, B=B)

    # H2 primary: HMM vs Kalman on MaxDD (less negative = improvement)
    mdd_kalman_col = [c for c in df.columns if "KALMAN" in c.upper() and "max_dd" in c.lower()
                      and "HMM" not in c.upper() and "ADAPTIVE" not in c.upper()
                      and "VGATE" not in c.upper()][0]
    mdd_hmm_col    = [c for c in df.columns if "HMM" in c.upper() and "max_dd" in c.lower()][0]
    print(f"MaxDD columns: Kalman={mdd_kalman_col!r}, HMM={mdd_hmm_col!r}")

    mdd_kalman = df[mdd_kalman_col].values.astype(float)
    mdd_hmm    = df[mdd_hmm_col].values.astype(float)

    # H2 primary: MDD_HMM - MDD_Kalman > 0 (less negative = improvement), one-sided
    h2_mdd_diffs = mdd_hmm - mdd_kalman   # positive = HMM has less severe drawdown
    h2_mdd_p_block = block_bootstrap_pvalue(h2_mdd_diffs, block=BLOCK, B=B)

    # H2 secondary: HMM vs Kalman Sharpe
    h2_sharpe_diffs = hmm - kalman
    h2_sharpe_p_block = block_bootstrap_pvalue(h2_sharpe_diffs, block=BLOCK, B=B)

    try:
        from scipy.stats import wilcoxon as scipy_wilcoxon
        h1_p_nominal        = scipy_wilcoxon(h1_diffs,        alternative="two-sided").pvalue
        h2_mdd_p_nominal    = scipy_wilcoxon(h2_mdd_diffs,    alternative="greater").pvalue
        h2_sharpe_p_nominal = scipy_wilcoxon(h2_sharpe_diffs, alternative="two-sided").pvalue
    except (ImportError, ValueError):
        h1_p_nominal = h2_mdd_p_nominal = h2_sharpe_p_nominal = float("nan")

    results = pd.DataFrame({
        "Test": [
            "H1 (Kalman vs OLS, Sharpe, two-sided)",
            "H2 primary (HMM vs Kalman, MaxDD, one-sided)",
            "H2 secondary (HMM vs Kalman, Sharpe, two-sided)",
        ],
        "N_folds": [len(h1_diffs)]*3,
        "N_positive": [
            int(np.sum(h1_diffs > 0)),
            int(np.sum(h2_mdd_diffs > 0)),
            int(np.sum(h2_sharpe_diffs > 0)),
        ],
        "Wilcoxon_W_nominal": [
            wilcoxon_stat(h1_diffs),
            wilcoxon_stat(h2_mdd_diffs),
            wilcoxon_stat(h2_sharpe_diffs),
        ],
        "p_nominal_wilcoxon": [h1_p_nominal, h2_mdd_p_nominal, h2_sharpe_p_nominal],
        "p_block_bootstrap":  [h1_p_block, h2_mdd_p_block, h2_sharpe_p_block],
        "Block_size": [BLOCK]*3,
        "B_resamples": [B]*3,
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT, index=False)
    print("\n=== Block-Bootstrap Corrected p-values ===")
    print(results.to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
