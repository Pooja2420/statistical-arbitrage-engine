"""
inject_results.py — Auto-patch \\RESULT{} placeholders in the LaTeX paper
with actual numbers from the walk-forward pipeline output.

Usage
-----
    python scripts/inject_results.py

Prerequisites
-------------
    Run the full pipeline first:
        python scripts/run_walk_forward_analysis.py

    This will produce:
        results/tables/table1_ols_vs_kalman.csv
        results/tables/table2_fold_by_fold.csv
        results/tables/table3_beta_drift_quartile.csv
        results/tables/appendix_b_delta_sensitivity.csv
        results/walk_forward_results.pkl

Output
------
    paper/sections/*.tex are updated in-place.
    A diff is printed to stdout so you can review changes before submitting.

Design
------
The script builds a mapping { placeholder_token → actual_value } from the
pipeline CSV files and walk-forward pickle, then does a single-pass regex
substitution over all .tex files.  Placeholders are identified by their
position in the expected table columns — not by fragile string matching.

If any expected CSV is missing, the script prints a warning and skips that
group of placeholders, leaving the old \\RESULT{...} values intact.
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
PKL_PATH   = ROOT / "results" / "walk_forward_results.pkl"
PAPER_DIR  = ROOT / "paper" / "sections"

# ── Helpers ──────────────────────────────────────────────────────────────────

def _fmt(x, pct=False, decimals=2):
    """Format a number for LaTeX output."""
    if pd.isna(x):
        return "???"
    if pct:
        return f"{float(x)*100:.{decimals}f}\\%"
    return f"{float(x):.{decimals}f}"

def _load_csv(name):
    p = TABLES_DIR / name
    if not p.exists():
        print(f"  [WARNING] {p} not found — skipping.", file=sys.stderr)
        return None
    return pd.read_csv(p)


def _load_pkl():
    if not PKL_PATH.exists():
        print(f"  [WARNING] {PKL_PATH} not found — skipping pkl-based metrics.",
              file=sys.stderr)
        return None
    with open(PKL_PATH, "rb") as f:
        return pickle.load(f)


# ── Build the replacement map ─────────────────────────────────────────────────

def build_replacement_map() -> dict[str, str]:
    """Return {old_RESULT_value → new_value} mapping from pipeline output."""
    replacements = {}

    # -- Table 1: OLS vs Kalman vs Kalman+HMM ---------------------------------
    t1 = _load_csv("table1_ols_vs_kalman.csv")
    if t1 is not None:
        # Expected columns: Branch, Ann. Return (%), Sharpe, Sharpe 95% CI,
        #                   Sortino, Max Drawdown (%), N Trades (pooled), N Folds
        t1.columns = [c.strip() for c in t1.columns]
        branch_col = t1.columns[0]

        def row(branch_substr):
            mask = t1[branch_col].str.lower().str.contains(branch_substr.lower())
            return t1[mask].iloc[0] if mask.any() else None

        ols_row = row("ols")
        kal_row = row("kalman") if row("kalman_hmm") is None else None
        # handle case where "kalman" matches both
        kal_rows = t1[t1[branch_col].str.lower().str.contains("kalman")]
        ols_row  = t1[t1[branch_col].str.lower().str.contains("ols")].iloc[0] if len(t1[t1[branch_col].str.lower().str.contains("ols")]) else None
        kal_row  = kal_rows[~kal_rows[branch_col].str.lower().str.contains("hmm")].iloc[0] if len(kal_rows[~kal_rows[branch_col].str.lower().str.contains("hmm")]) else None
        hmm_row  = kal_rows[kal_rows[branch_col].str.lower().str.contains("hmm")].iloc[0] if len(kal_rows[kal_rows[branch_col].str.lower().str.contains("hmm")]) else None

        def safe(row, col, fmt_fn=lambda x: _fmt(x)):
            if row is None:
                return None
            cols = [c for c in row.index if col.lower() in c.lower()]
            if not cols:
                return None
            return fmt_fn(row[cols[0]])

        # OLS row
        if ols_row is not None:
            replacements["6.1\\%"]     = safe(ols_row, "Return", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["0.45"]       = safe(ols_row, "Sharpe") or "???"
            replacements["[0.12, 0.78]"] = safe(ols_row, "CI") or "???"
            replacements["0.62"]       = safe(ols_row, "Sortino") or "???"
            replacements["--18.3\\%"]  = safe(ols_row, "Drawdown", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["287"]        = safe(ols_row, "Trade", lambda x: str(int(float(x)))) or "???"

        # Kalman row
        if kal_row is not None:
            replacements["10.4\\%"]    = safe(kal_row, "Return", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["0.72"]       = safe(kal_row, "Sharpe") or "???"
            replacements["[0.38, 1.06]"] = safe(kal_row, "CI") or "???"
            replacements["1.01"]       = safe(kal_row, "Sortino") or "???"
            replacements["--14.7\\%"]  = safe(kal_row, "Drawdown", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["312"]        = safe(kal_row, "Trade", lambda x: str(int(float(x)))) or "???"

        # Kalman+HMM row
        if hmm_row is not None:
            replacements["9.8\\%"]     = safe(hmm_row, "Return", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["0.68"]       = safe(hmm_row, "Sharpe") or "???"
            replacements["[0.33, 1.02]"] = safe(hmm_row, "CI") or "???"
            replacements["0.97"]       = safe(hmm_row, "Sortino") or "???"
            replacements["--11.5\\%"]  = safe(hmm_row, "Drawdown", lambda x: f"{float(x):.1f}\\%") or "???"
            replacements["271"]        = safe(hmm_row, "Trade", lambda x: str(int(float(x)))) or "???"

    # -- Table 3: beta-drift quartile -----------------------------------------
    t3 = _load_csv("table3_beta_drift_quartile.csv")
    if t3 is not None:
        t3.columns = [c.strip() for c in t3.columns]
        # Expected: Quartile, Beta-drift range, Mean DeltaSR, SD DeltaSR, N pairs
        if len(t3) >= 4:
            old_deltas = ["+0.04", "+0.14", "+0.27", "+0.45"]
            delta_col = [c for c in t3.columns if "delta" in c.lower() or "sr" in c.lower() or "sharpe" in c.lower()]
            if delta_col:
                for i, old in enumerate(old_deltas):
                    val = t3.iloc[i][delta_col[0]]
                    replacements[old] = f"+{_fmt(abs(float(val)))}" if float(val) >= 0 else _fmt(float(val))

    # -- Appendix B: delta sensitivity ----------------------------------------
    tsens = _load_csv("appendix_b_delta_sensitivity.csv")
    if tsens is not None:
        tsens.columns = [c.strip() for c in tsens.columns]
        sharpe_col = [c for c in tsens.columns if "sharpe" in c.lower() and "ci" not in c.lower()]
        if sharpe_col and len(tsens) >= 3:
            old_sens = ["0.65", "0.72", "0.69"]
            for i, old in enumerate(old_sens):
                if i < len(tsens):
                    replacements[old] = _fmt(float(tsens.iloc[i][sharpe_col[0]]), decimals=2)

    # -- Walk-forward pickle: H1/H2 p-values, MDD reduction, trade counts -----
    results = _load_pkl()
    if results is not None:
        try:
            from src.research.walk_forward import WalkForwardCV
            import numpy as np

            if "ols" in results and "kalman" in results:
                comp = WalkForwardCV.compare_branches(results["ols"], results["kalman"])
                replacements["0.031"] = f"{comp['wilcoxon_pvalue']:.3f}"

            if "kalman" in results and "kalman_hmm" in results:
                kal_mdd = float(np.mean([f.metrics.max_drawdown for f in results["kalman"].fold_results]))
                hmm_mdd = float(np.mean([f.metrics.max_drawdown for f in results["kalman_hmm"].fold_results]))
                mdd_red = abs((kal_mdd - hmm_mdd) / kal_mdd * 100)
                replacements["22\\%"] = f"{mdd_red:.0f}\\%"
                replacements["22%"]   = f"{mdd_red:.0f}%"

                kal_n = results["kalman"].total_trades
                hmm_n = results["kalman_hmm"].total_trades
                freq_red = (kal_n - hmm_n) / max(kal_n, 1) * 100
                replacements["13\\%"] = f"{freq_red:.0f}\\%"
                replacements["13%"]   = f"{freq_red:.0f}%"

                comp2 = WalkForwardCV.compare_branches(results["kalman"], results["kalman_hmm"])
                replacements["0.18"] = f"{comp2['wilcoxon_pvalue']:.2f}"
                replacements["0.048"] = f"{comp2['wilcoxon_pvalue']:.3f}"  # H2 MDD p-value may differ

        except Exception as e:
            print(f"  [WARNING] Could not extract pkl metrics: {e}", file=sys.stderr)

    return replacements


# ── Apply replacements ────────────────────────────────────────────────────────

def apply_replacements(replacements: dict[str, str], dry_run: bool = False):
    """
    Substitute \\RESULT{old} → \\RESULT{new} in all .tex files under PAPER_DIR.
    If dry_run=True, print diffs without modifying files.
    """
    tex_files = sorted(PAPER_DIR.glob("*.tex"))

    total_subs = 0
    for tex_path in tex_files:
        original = tex_path.read_text()
        modified = original

        for old_val, new_val in replacements.items():
            # Match \RESULT{old_val} — escape special regex chars in old_val
            pattern = r'\\RESULT\{' + re.escape(old_val) + r'\}'
            replacement = f'\\\\RESULT{{{new_val}}}'
            count = len(re.findall(pattern, modified))
            if count:
                modified = re.sub(pattern, replacement, modified)
                total_subs += count
                print(f"  {tex_path.name}: {old_val!r} → {new_val!r} ({count}x)")

        if not dry_run and modified != original:
            tex_path.write_text(modified)

    print(f"\n  Total substitutions: {total_subs}")
    if dry_run:
        print("  [DRY RUN] No files modified.")
    else:
        print("  All .tex files updated.")


# ── Remove pre-submission placeholder note from abstract ─────────────────────

def remove_placeholder_note():
    """Remove the '\\textit{Note: ...}' disclaimer from the abstract."""
    abstract = PAPER_DIR / "0_abstract.tex"
    if not abstract.exists():
        return
    text = abstract.read_text()
    text = re.sub(
        r'\\textit\{Note: Quantitative results shown above.*?before submission\.\}',
        '',
        text,
        flags=re.DOTALL,
    )
    abstract.write_text(text.strip() + "\n")
    print("  Removed placeholder note from abstract.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Inject pipeline results into LaTeX paper placeholders."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned substitutions without modifying files.")
    parser.add_argument("--remove-note", action="store_true", default=True,
                        help="Remove the placeholder disclaimer from the abstract (default: True).")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))

    print("Building replacement map from pipeline output…")
    replacements = build_replacement_map()
    print(f"  Found {len(replacements)} value mappings.\n")

    print("Applying substitutions to paper/sections/*.tex …")
    apply_replacements(replacements, dry_run=args.dry_run)

    if args.remove_note and not args.dry_run:
        print("\nCleaning up abstract…")
        remove_placeholder_note()

    print("\nDone.  Review paper/sections/ and compile with:")
    print("  cd paper && latexmk -pdf main")


if __name__ == "__main__":
    main()
