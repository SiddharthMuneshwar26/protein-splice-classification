"""Splitting: stratification, homology-aware grouping, and leakage detection."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from src.datasets import class_balance, load_splice_dataset
from src.protein_classifier import stratified_three_way
from src.splits import (
    cluster_by_identity,
    homology_aware_split,
    jaccard_matrix,
    leakage_report,
)


# ---------------------------------------------------------------------------
# stratified three-way split
# ---------------------------------------------------------------------------
def test_three_way_split_is_disjoint_and_complete():
    y = np.repeat([0, 1, 2], 100)
    tr, va, te = stratified_three_way(len(y), y, 0.2, 0.15, seed=0)

    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) & set(te)) == 0
    assert len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(y)


def test_three_way_split_preserves_class_proportions():
    y = np.repeat([0, 1, 2], 100)
    tr, va, te = stratified_three_way(len(y), y, 0.2, 0.15, seed=0)

    for idx in (tr, va, te):
        counts = np.bincount(y[idx], minlength=3)
        # every class present, and no class more than 1 off from equal thirds
        assert (counts > 0).all()
        assert counts.max() - counts.min() <= 1


def test_three_way_split_is_deterministic_given_seed():
    y = np.repeat([0, 1], 50)
    a = stratified_three_way(len(y), y, 0.2, 0.15, seed=7)
    b = stratified_three_way(len(y), y, 0.2, 0.15, seed=7)
    for x, z in zip(a, b):
        np.testing.assert_array_equal(x, z)


def test_different_seeds_give_different_splits():
    y = np.repeat([0, 1], 100)
    a, _, _ = stratified_three_way(len(y), y, 0.2, 0.15, seed=1)
    b, _, _ = stratified_three_way(len(y), y, 0.2, 0.15, seed=2)
    assert not np.array_equal(np.sort(a), np.sort(b))


# ---------------------------------------------------------------------------
# StratifiedKFold as used by the genomic task
# ---------------------------------------------------------------------------
def test_cv_splitter_is_stratified_and_covers_every_sample():
    y = np.array([0] * 550 + [1] * 450)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1337)

    overall = y.mean()
    seen = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in skf.split(np.zeros(len(y)), y):
        assert len(set(train_idx) & set(test_idx)) == 0
        seen[test_idx] += 1
        # each fold's positive rate within 3 points of the overall rate
        assert abs(y[test_idx].mean() - overall) < 0.03
        assert abs(y[train_idx].mean() - overall) < 0.03

    assert (seen == 1).all(), "every sample must be tested exactly once"


def test_cv_folds_are_balanced_in_size():
    y = np.array([0] * 550 + [1] * 450)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1337)
    sizes = [len(te) for _, te in skf.split(np.zeros(len(y)), y)]
    assert max(sizes) - min(sizes) <= 1


def test_real_splice_data_folds_are_stratified(cfg, sample_splice_file):
    frame, _ = load_splice_dataset(cfg, data_path=sample_splice_file)
    y = frame["y"].to_numpy()
    overall = class_balance(y)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    for _, test_idx in skf.split(np.zeros(len(y)), y):
        fold = class_balance(y[test_idx])
        for cls, frac in overall.items():
            assert abs(fold.get(cls, 0) - frac) < 0.05


# ---------------------------------------------------------------------------
# Jaccard similarity and clustering
# ---------------------------------------------------------------------------
def test_jaccard_identical_sequences_is_one():
    J = jaccard_matrix(["ACGTACGTAC", "ACGTACGTAC"], k=3)
    assert J[0, 1] == pytest.approx(1.0)


def test_jaccard_disjoint_sequences_is_zero():
    J = jaccard_matrix(["AAAAAAAA", "CCCCCCCC"], k=3)
    assert J[0, 1] == pytest.approx(0.0)


def test_jaccard_is_symmetric_with_unit_diagonal():
    seqs = ["ACGTACGT", "ACGTTTTT", "GGCCGGCC", "ACGTACGA"]
    J = jaccard_matrix(seqs, k=3)
    np.testing.assert_allclose(J, J.T, rtol=1e-9)
    np.testing.assert_allclose(np.diag(J), 1.0)


def test_clustering_groups_near_duplicates():
    """Two near-identical sequences must share a cluster; a distinct one must not."""
    seqs = ["ACGTACGTACGTACGTACGT",
            "ACGTACGTACGTACGTACGA",   # one substitution
            "TTTTTTTTTTTTTTTTTTTT"]
    labels = cluster_by_identity(seqs, threshold=0.5, k=3)

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_clustering_singletons_when_threshold_is_strict():
    seqs = ["ACGTACGTAA", "ACGTACGTAC", "TTTTGGGGCC"]
    labels = cluster_by_identity(seqs, threshold=0.999, k=3)
    assert len(set(labels)) == 3


# ---------------------------------------------------------------------------
# homology-aware split
# ---------------------------------------------------------------------------
def test_homology_split_puts_no_cluster_on_both_sides():
    rng = np.random.default_rng(0)
    seqs, y = [], []
    # 20 clusters of 5 near-identical sequences each, 2 classes
    for c in range(20):
        base = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=80))
        for j in range(5):
            mutated = list(base)
            mutated[j] = "A"
            seqs.append("".join(mutated))
            y.append(c % 2)
    y = np.array(y)

    tr, va, te, info = homology_aware_split(seqs, y, test_size=0.2,
                                            val_size=0.25, threshold=0.5,
                                            k=5, seed=0)
    groups = cluster_by_identity(seqs, threshold=0.5, k=5)

    assert set(groups[tr]).isdisjoint(set(groups[te]))
    assert set(groups[va]).isdisjoint(set(groups[te]))
    assert set(groups[tr]).isdisjoint(set(groups[va]))
    assert len(set(tr) & set(te)) == 0
    assert info["n_clusters"] >= 20


def test_homology_split_keeps_both_classes_everywhere():
    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=60))
            for _ in range(200)]
    y = np.array([i % 2 for i in range(200)])

    tr, va, te, _ = homology_aware_split(seqs, y, test_size=0.2, val_size=0.2,
                                         threshold=0.5, k=5, seed=0)
    for idx in (tr, va, te):
        assert len(np.unique(y[idx])) == 2


# ---------------------------------------------------------------------------
# leakage detection
# ---------------------------------------------------------------------------
def test_leakage_report_flags_a_deliberately_leaky_split():
    """A split that puts identical sequences on both sides must be detected."""
    seqs = ["ACGTACGTACGTACGT"] * 10 + ["TTTTGGGGCCCCAAAA"] * 10
    train_idx = list(range(0, 20, 2))
    test_idx = list(range(1, 20, 2))

    rep = leakage_report(seqs, train_idx, test_idx, k=3)
    assert rep["frac_test_with_train_neighbour_above_0.9"] == pytest.approx(1.0)
    assert rep["median_max_jaccard"] == pytest.approx(1.0)


def test_leakage_report_clean_on_disjoint_sequences():
    rng = np.random.default_rng(2)
    a = ["".join(rng.choice(list("AC"), size=60)) for _ in range(10)]
    b = ["".join(rng.choice(list("GT"), size=60)) for _ in range(10)]
    seqs = a + b

    rep = leakage_report(seqs, list(range(10)), list(range(10, 20)), k=4)
    assert rep["frac_test_with_train_neighbour_above_0.5"] == pytest.approx(0.0)
