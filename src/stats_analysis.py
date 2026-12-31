"""Statistical analysis with statsmodels.

Two genuine uses, not decoration:

1. **An interpretable logistic regression with coefficients and p-values** on a
   small set of biologically motivated features for the splice-junction task.
   This tests a specific mechanistic hypothesis -- that the CNN beats the
   bag-of-k-mers arm because splice sites are *positional* motifs (the GT donor
   and AG acceptor sit at fixed offsets from the junction) and k-mer frequency
   features discard position entirely. If two position-specific indicator
   variables carry most of the signal, that explanation holds.

2. **A paired comparison of cross-validation fold scores** between models,
   reported with the Nadeau-Bengio variance correction as well as the naive
   paired t-test, because the naive test is anti-conservative on CV folds:
   folds share training data, so the fold scores are not independent and the
   ordinary t-test understates the variance and over-rejects.

Run::

    python -m src.stats_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_dirs, load_config, set_global_seed
from src.datasets import load_splice_dataset
from src.preprocess import gc_content


# ---------------------------------------------------------------------------
# 1. Interpretable logistic regression
# ---------------------------------------------------------------------------
def build_interpretable_features(frame: pd.DataFrame, junction_pos: int = 30) -> pd.DataFrame:
    """A handful of hand-built, biologically meaningful features.

    In this dataset each sequence is a 60 bp window whose candidate junction
    sits between index 29 and index 30 (0-based), i.e. ``junction_pos``.

    * ``gt_donor`` -- the canonical GT dinucleotide at the start of an intron,
      expected immediately *after* the junction in an exon->intron (EI) window.
    * ``ag_acceptor`` -- the canonical AG at the end of an intron, expected
      immediately *before* the junction in an intron->exon (IE) window.
    * ``gt_count`` / ``ag_count`` -- how often those dinucleotides occur
      *anywhere* in the window. These are the position-blind counterparts, and
      they are the whole point of the comparison: a bag-of-k-mers model can see
      these but not the two above.
    * ``gc_content`` -- a generic composition control.
    """
    rows = []
    for seq in frame["sequence"]:
        rows.append({
            "gt_donor": int(seq[junction_pos : junction_pos + 2] == "GT"),
            "ag_acceptor": int(seq[junction_pos - 2 : junction_pos] == "AG"),
            "gt_count": seq.count("GT"),
            "ag_count": seq.count("AG"),
            "gc_content": gc_content(seq),
        })
    out = pd.DataFrame(rows)
    out["y"] = frame["y"].to_numpy()
    return out


def fit_logit(features: pd.DataFrame) -> tuple[str, dict]:
    """Fit ``statsmodels`` Logit and return (summary text, parsed results)."""
    import statsmodels.api as sm

    X = features.drop(columns=["y"])
    X = sm.add_constant(X)
    y = features["y"]

    model = sm.Logit(y, X)
    res = model.fit(disp=False, maxiter=200)

    parsed = {
        "n_observations": int(res.nobs),
        "pseudo_r_squared_mcfadden": float(res.prsquared),
        "log_likelihood": float(res.llf),
        "llr_p_value": float(res.llr_pvalue),
        "terms": {},
    }
    conf = res.conf_int()
    for name in res.params.index:
        parsed["terms"][name] = {
            "coefficient": float(res.params[name]),
            "odds_ratio": float(np.exp(res.params[name])),
            "std_err": float(res.bse[name]),
            "z": float(res.tvalues[name]),
            "p_value": float(res.pvalues[name]),
            "ci_low": float(conf.loc[name, 0]),
            "ci_high": float(conf.loc[name, 1]),
        }
    return str(res.summary()), parsed


# ---------------------------------------------------------------------------
# 2. Comparing cross-validation fold scores
# ---------------------------------------------------------------------------
def corrected_paired_t_test(scores_a: list[float], scores_b: list[float],
                            test_frac: float) -> dict:
    """Paired comparison of per-fold scores, naive and variance-corrected.

    The naive paired t-test treats the k fold scores as k independent
    measurements. They are not: in k-fold CV every pair of training sets
    overlaps in roughly ``(k-2)/(k-1)`` of their data, so the differences are
    positively correlated and the naive test's standard error is too small.

    The Nadeau-Bengio correction inflates the variance by
    ``1/k + test_frac/(1 - test_frac)`` instead of ``1/k``, which accounts for
    that reuse.  Both are reported: the naive p-value is the one most papers
    print, the corrected one is the one to believe.

    Nadeau & Bengio, "Inference for the Generalization Error",
    Machine Learning 52(3), 2003.
    """
    from scipy import stats

    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    d = a - b
    k = len(d)
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))

    naive_t, naive_p = stats.ttest_rel(a, b)

    corrected_var = var_d * (1.0 / k + test_frac / (1.0 - test_frac))
    corrected_t = mean_d / np.sqrt(corrected_var) if corrected_var > 0 else np.inf
    corrected_p = float(2 * (1 - stats.t.cdf(abs(corrected_t), df=k - 1)))

    # Effect size, which survives the small-k problem better than any p-value.
    cohens_d = mean_d / np.sqrt(var_d) if var_d > 0 else np.inf

    return {
        "n_folds": k,
        "mean_difference": mean_d,
        "std_difference": float(np.sqrt(var_d)),
        "naive_paired_t": float(naive_t),
        "naive_p_value": float(naive_p),
        "corrected_t": float(corrected_t),
        "corrected_p_value": corrected_p,
        "cohens_d": float(cohens_d),
        "test_fraction_used": test_frac,
        "note": ("The naive p-value is anti-conservative: k-fold training sets "
                 "overlap, so fold scores are not independent. Prefer the "
                 "corrected value."),
    }


def wilcoxon_fallback(scores_a: list[float], scores_b: list[float]) -> dict:
    """Non-parametric alternative, which makes no normality assumption.

    With 5 folds its minimum attainable p-value is 0.0625, so it can never
    reach p < 0.05 -- which is itself worth stating: 5 folds is simply not many
    samples to test with.
    """
    from scipy import stats

    try:
        stat, p = stats.wilcoxon(scores_a, scores_b)
        return {"statistic": float(stat), "p_value": float(p),
                "min_attainable_p": float(2 ** -(len(scores_a) - 1))}
    except ValueError as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(cfg: dict) -> dict:
    ensure_dirs(cfg)
    set_global_seed(cfg["seed"])
    reports_dir = Path(cfg["paths"]["reports"])
    results: dict = {}

    print("=" * 74)
    print("STATISTICAL ANALYSIS (statsmodels)")
    print("=" * 74)

    # --- 1. interpretable logistic regression ------------------------------
    print("\n[1/2] Logistic regression with p-values: are splice sites "
          "POSITIONAL motifs?")
    frame, _ = load_splice_dataset(cfg)
    feats = build_interpretable_features(frame)
    summary_text, parsed = fit_logit(feats)
    results["logit"] = parsed

    print(f"\n{summary_text}\n")
    print(f"McFadden pseudo-R^2: {parsed['pseudo_r_squared_mcfadden']:.4f}")
    print("\nOdds ratios:")
    for name, t in parsed["terms"].items():
        if name == "const":
            continue
        star = ("***" if t["p_value"] < 0.001 else
                "**" if t["p_value"] < 0.01 else
                "*" if t["p_value"] < 0.05 else "n.s.")
        print(f"  {name:<14} OR {t['odds_ratio']:>10.4f}   "
              f"p = {t['p_value']:.3e}  {star}")

    # The same model with the two POSITIONAL features removed, to quantify
    # exactly how much of the fit they carry.
    reduced = feats.drop(columns=["gt_donor", "ag_acceptor"])
    _, parsed_reduced = fit_logit(reduced)
    results["logit_without_positional_features"] = parsed_reduced
    drop = (parsed["pseudo_r_squared_mcfadden"]
            - parsed_reduced["pseudo_r_squared_mcfadden"])
    results["pseudo_r2_attributable_to_position"] = float(drop)
    print(f"\n  Pseudo-R^2 with positional features:    "
          f"{parsed['pseudo_r_squared_mcfadden']:.4f}")
    print(f"  Pseudo-R^2 with position-blind counts:  "
          f"{parsed_reduced['pseudo_r_squared_mcfadden']:.4f}")
    print(f"  -> {drop:.4f} of the fit is attributable to WHERE the "
          f"dinucleotides are, not how many there are.")

    # --- 2. model comparison across CV folds -------------------------------
    print("\n[2/2] Comparing cross-validation fold scores")
    gen_path = reports_dir / "genomic_results.json"
    if not gen_path.exists():
        print(f"  skipped: {gen_path.name} not found -- run src.genomic_cnn first")
        results["fold_comparison"] = {"skipped": "genomic_results.json missing"}
    else:
        gen = json.loads(gen_path.read_text(encoding="utf-8"))
        k = gen["kmer_k"]
        test_frac = 1.0 / cfg["genomic"]["cv"]["n_splits"]

        comparisons = {}
        pairs = [
            ("cnn", f"kmer_k{k}_gbm", "1D-CNN vs k-mer+GBM"),
            ("cnn", f"kmer_k{k}_logreg", "1D-CNN vs k-mer+LogReg"),
            (f"kmer_k{k}_gbm", f"kmer_k{k}_logreg", "k-mer+GBM vs k-mer+LogReg"),
        ]
        for a_key, b_key, label in pairs:
            for metric in ("roc_auc", "mcc"):
                a = gen[a_key][metric]["folds"]
                b = gen[b_key][metric]["folds"]
                res = corrected_paired_t_test(a, b, test_frac)
                res["wilcoxon"] = wilcoxon_fallback(a, b)
                comparisons[f"{label} [{metric}]"] = res
                print(f"  {label:<28} {metric:<8} "
                      f"diff {res['mean_difference']:+.4f}  "
                      f"naive p {res['naive_p_value']:.2e}  "
                      f"corrected p {res['corrected_p_value']:.2e}  "
                      f"d {res['cohens_d']:.2f}")
        results["fold_comparison"] = comparisons

    # --- write -------------------------------------------------------------
    (reports_dir / "statsmodels_logit_summary.txt").write_text(
        summary_text, encoding="utf-8")
    out = reports_dir / "stats_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nresults -> {out}")
    print(f"summary -> {reports_dir / 'statsmodels_logit_summary.txt'}")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="statsmodels analyses.")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    run(load_config(args.config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
