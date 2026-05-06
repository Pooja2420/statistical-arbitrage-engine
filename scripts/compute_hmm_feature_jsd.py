"""
Compute per-feature Jensen-Shannon divergence between calm and turbulent HMM
emission distributions across all (fold, pair) combinations.

Used to assess whether all three HMM features contribute independently to
state discrimination (Appendix I).

Outputs: results/tables/hmm_feature_jsd.csv
"""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import pickle
import numpy as np
import pandas as pd
from scipy.stats import norm

PKL_PATH = BASE / "results/walk_forward_results.pkl"
OUT      = BASE / "results/tables/hmm_feature_jsd.csv"

FEATURE_NAMES = [
    "f1: Realised vol (10-day)",
    "f2: Autocorrelation ρ₁ (20-day)",
    "f3: ADF p-value (30-day)",
]


def gaussian_jsd(mu0, sigma0, mu1, sigma1, n_points=1000):
    """
    Numerical JSD between two 1-D Gaussians N(mu0,sigma0^2) and N(mu1,sigma1^2).
    JSD = 0.5 * KL(P||M) + 0.5 * KL(Q||M) where M = 0.5*(P+Q).
    """
    low  = min(mu0 - 4*sigma0, mu1 - 4*sigma1)
    high = max(mu0 + 4*sigma0, mu1 + 4*sigma1)
    x = np.linspace(low, high, n_points)
    p = norm.pdf(x, mu0, sigma0)
    q = norm.pdf(x, mu1, sigma1)
    m = 0.5 * (p + q)
    dx = x[1] - x[0]

    def kl(a, b):
        mask = (a > 0) & (b > 0)
        return np.sum(a[mask] * np.log(a[mask] / b[mask])) * dx

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    if not PKL_PATH.exists():
        print(f"Pipeline results not found at {PKL_PATH}.")
        print("Run scripts/run_walk_forward_analysis.py first.")
        return

    with open(PKL_PATH, "rb") as f:
        results = pickle.load(f)

    jsd_per_feature = [[] for _ in range(3)]

    for fold in results.get("folds", []):
        for pair_result in fold.get("pairs", []):
            hmm_model = pair_result.get("hmm_model")
            if hmm_model is None:
                continue
            try:
                means  = hmm_model.means_       # shape (2, 3)
                covars = hmm_model.covars_       # shape (2, 3) diagonal
                # calm=0, turbulent=1 by convention
                for fi in range(3):
                    mu0    = means[0, fi]
                    mu1    = means[1, fi]
                    sigma0 = np.sqrt(covars[0, fi])
                    sigma1 = np.sqrt(covars[1, fi])
                    jsd    = gaussian_jsd(mu0, sigma0, mu1, sigma1)
                    jsd_per_feature[fi].append(jsd)
            except (AttributeError, IndexError):
                continue

    rows = []
    for fi, name in enumerate(FEATURE_NAMES):
        vals = jsd_per_feature[fi]
        rows.append({
            "Feature":        name,
            "Mean JSD (nats)": round(float(np.mean(vals)), 3) if vals else float("nan"),
            "Std JSD":         round(float(np.std(vals)), 3) if vals else float("nan"),
            "N models":        len(vals),
            "Rank":            0,  # filled below
        })

    df = pd.DataFrame(rows)
    df["Rank"] = df["Mean JSD (nats)"].rank(ascending=False).astype(int)
    df = df.sort_values("Rank")

    print("=== HMM Feature JSD ===")
    print(df.to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
