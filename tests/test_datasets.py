"""Dataset assembly and statistical helpers, on the committed fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from src.datasets import class_balance, load_protein_dataset, load_splice_dataset
from src.stats_analysis import (
    build_interpretable_features,
    corrected_paired_t_test,
    fit_logit,
)


# ---------------------------------------------------------------------------
# protein dataset
# ---------------------------------------------------------------------------
def test_load_protein_sample(cfg, sample_protein_dir):
    frame, report = load_protein_dataset(cfg, data_dir=sample_protein_dir)

    assert len(frame) > 0
    assert set(frame.columns) == {"id", "label", "sequence", "length"}
    assert frame["label"].nunique() > 1, "fixtures must cover several families"
    assert (frame["length"] == frame["sequence"].str.len()).all()
    assert report.output_count == len(frame)


def test_protein_labels_come_from_filenames(cfg, sample_protein_dir):
    frame, _ = load_protein_dataset(cfg, data_dir=sample_protein_dir)
    stems = {f.stem for f in sample_protein_dir.glob("*.fasta")}
    assert set(frame["label"]) <= stems


def test_protein_balancing_equalises_classes(cfg, sample_protein_dir):
    frame, _ = load_protein_dataset(cfg, data_dir=sample_protein_dir, balance=True)
    counts = frame["label"].value_counts()
    assert counts.max() == counts.min(), "balance=True must equalise family sizes"


def test_protein_load_is_deterministic(cfg, sample_protein_dir):
    a, _ = load_protein_dataset(cfg, data_dir=sample_protein_dir)
    b, _ = load_protein_dataset(cfg, data_dir=sample_protein_dir)
    assert a["id"].tolist() == b["id"].tolist()


def test_protein_sequences_have_no_ambiguous_residues(cfg, sample_protein_dir):
    frame, _ = load_protein_dataset(cfg, data_dir=sample_protein_dir)
    banned = set(cfg["protein"]["qc"]["ambiguous_residues"])
    for seq in frame["sequence"]:
        assert not (set(seq) & banned)


def test_protein_missing_directory_raises(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        load_protein_dataset(cfg, data_dir=tmp_path)


# ---------------------------------------------------------------------------
# splice dataset
# ---------------------------------------------------------------------------
def test_load_splice_sample(cfg, sample_splice_file):
    frame, report = load_splice_dataset(cfg, data_path=sample_splice_file)

    assert len(frame) > 0
    assert set(frame["label"]) <= {"junction", "non_junction"}
    assert set(frame["y"]) <= {0, 1}
    assert report.output_count == len(frame)


def test_splice_sequences_are_fixed_length_and_clean(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    expected = cfg["genomic"]["sequence_length"]

    assert (frame["sequence"].str.len() == expected).all()
    for seq in frame["sequence"]:
        assert set(seq) <= set("ACGT"), "QC must remove ambiguity codes"


def test_splice_binary_mapping_matches_original_classes(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    pos = set(cfg["genomic"]["positive_classes"])

    for _, row in frame.iterrows():
        expected = 1 if row["original_class"] in pos else 0
        assert row["y"] == expected


def test_splice_has_both_classes(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    assert frame["y"].nunique() == 2


def test_class_balance_sums_to_one():
    y = np.array([0] * 7 + [1] * 3)
    b = class_balance(y)
    assert sum(b.values()) == pytest.approx(1.0)
    assert b[0] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# statsmodels helpers
# ---------------------------------------------------------------------------
def test_interpretable_features_detect_positional_motifs(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    feats = build_interpretable_features(frame)

    assert set(feats.columns) == {"gt_donor", "ag_acceptor", "gt_count",
                                  "ag_count", "gc_content", "y"}
    assert set(feats["gt_donor"]) <= {0, 1}
    assert set(feats["ag_acceptor"]) <= {0, 1}
    # the positional motifs must be enriched in the positive class
    assert feats.loc[feats["y"] == 1, "gt_donor"].mean() > \
           feats.loc[feats["y"] == 0, "gt_donor"].mean()


def test_gt_donor_indicator_is_exactly_positional():
    """The indicator must read the junction position, not search the sequence."""
    import pandas as pd

    seq_with_central_gt = "A" * 30 + "GT" + "A" * 28
    seq_with_offset_gt = "GT" + "A" * 58
    frame = pd.DataFrame({"sequence": [seq_with_central_gt, seq_with_offset_gt],
                          "y": [1, 0]})
    feats = build_interpretable_features(frame, junction_pos=30)

    assert feats.loc[0, "gt_donor"] == 1
    assert feats.loc[1, "gt_donor"] == 0, "a GT elsewhere must not set the flag"
    assert feats.loc[1, "gt_count"] == 1, "but it is still counted position-blind"


def test_fit_logit_returns_pvalues(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    feats = build_interpretable_features(frame)
    summary, parsed = fit_logit(feats)

    assert "Logit Regression Results" in summary
    assert parsed["n_observations"] == len(feats)
    assert 0.0 <= parsed["pseudo_r_squared_mcfadden"] <= 1.0
    for term in ("gt_donor", "ag_acceptor", "gc_content"):
        assert 0.0 <= parsed["terms"][term]["p_value"] <= 1.0
        assert np.isfinite(parsed["terms"][term]["coefficient"])


# ---------------------------------------------------------------------------
# corrected t-test
# ---------------------------------------------------------------------------
def test_corrected_t_test_is_more_conservative_than_naive():
    """The whole point of the correction: a larger p-value for the same data."""
    a = [0.91, 0.93, 0.92, 0.94, 0.90]
    b = [0.85, 0.86, 0.84, 0.87, 0.85]
    res = corrected_paired_t_test(a, b, test_frac=0.2)

    assert res["mean_difference"] > 0
    assert res["corrected_p_value"] > res["naive_p_value"]
    assert abs(res["corrected_t"]) < abs(res["naive_paired_t"])
    assert res["n_folds"] == 5


def test_corrected_t_test_identical_scores_give_no_difference():
    a = [0.9, 0.9, 0.9, 0.9, 0.9]
    res = corrected_paired_t_test(a, list(a), test_frac=0.2)
    assert res["mean_difference"] == pytest.approx(0.0)


def test_corrected_t_test_sign_follows_argument_order():
    a = [0.9, 0.91, 0.89, 0.92, 0.90]
    b = [0.8, 0.81, 0.79, 0.82, 0.80]
    fwd = corrected_paired_t_test(a, b, 0.2)
    rev = corrected_paired_t_test(b, a, 0.2)

    assert fwd["mean_difference"] == pytest.approx(-rev["mean_difference"])
    assert fwd["corrected_p_value"] == pytest.approx(rev["corrected_p_value"])
