"""Featurisation: k-mers, composition, GC content, one-hot encoding."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocess import (
    DNA_BASES,
    STANDARD_AA,
    aa_composition,
    gc_content,
    kmer_counts,
    kmer_matrix,
    kmer_strings,
    one_hot_batch,
    one_hot_encode,
)


# ---------------------------------------------------------------------------
# GC content
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seq,expected", [
    ("GCGC", 1.0),
    ("ATAT", 0.0),
    ("ACGT", 0.5),
    ("", 0.0),
])
def test_gc_content_known_values(seq, expected):
    assert gc_content(seq) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# amino-acid composition
# ---------------------------------------------------------------------------
def test_aa_composition_sums_to_one_for_standard_residues():
    comp = aa_composition("ACDEFGHIKLMNPQRSTVWY")
    assert comp.shape == (20,)
    assert comp.sum() == pytest.approx(1.0)
    assert np.allclose(comp, 1 / 20)


def test_aa_composition_excludes_nonstandard_from_numerator_not_denominator():
    """X is counted in the length but has no column, so the vector sums to <1."""
    comp = aa_composition("AAAX")
    assert comp[STANDARD_AA.index("A")] == pytest.approx(0.75)
    assert comp.sum() == pytest.approx(0.75)


def test_aa_composition_empty():
    assert aa_composition("").sum() == 0.0


# ---------------------------------------------------------------------------
# k-mer counting
# ---------------------------------------------------------------------------
def test_kmer_counts_overlapping():
    counts = kmer_counts("AAAA", k=2)
    assert counts["AA"] == 3, "k-mers must overlap: AAAA contains 3 AA dimers"


def test_kmer_counts_total_is_length_minus_k_plus_one():
    seq = "ACGTACGTAC"
    for k in (1, 2, 3, 4):
        assert sum(kmer_counts(seq, k).values()) == len(seq) - k + 1


def test_kmer_counts_alphabet_filter_skips_bad_kmers():
    counts = kmer_counts("ACGNACG", k=3, alphabet="ACGT")
    assert "CGN" not in counts and "GNA" not in counts and "NAC" not in counts
    assert counts["ACG"] == 2


def test_kmer_counts_rejects_bad_k():
    with pytest.raises(ValueError):
        kmer_counts("ACGT", k=0)


def test_kmer_counts_shorter_than_k_is_empty():
    assert kmer_counts("AC", k=5) == {}


def test_kmer_strings_roundtrip():
    out = kmer_strings(["ACGT"], k=2)
    assert out == ["AC CG GT"]


# ---------------------------------------------------------------------------
# k-mer matrix
# ---------------------------------------------------------------------------
def test_kmer_matrix_shape_and_vocabulary():
    seqs = ["ACGTACGT", "TTTTTTTT", "ACGTTTTT"]
    M, vec = kmer_matrix(seqs, k=3, use_tfidf=False)
    assert M.shape[0] == len(seqs)
    assert M.shape[1] == len(vec.vocabulary_)
    assert M.shape[1] > 0


def test_kmer_matrix_counts_are_correct_without_tfidf():
    M, vec = kmer_matrix(["AAAA"], k=2, use_tfidf=False)
    col = vec.vocabulary_["AA"]
    assert M[0, col] == 3


def test_kmer_matrix_max_features_is_respected():
    seqs = ["ACGT" * 20, "TGCA" * 20, "GGCC" * 20]
    M, _ = kmer_matrix(seqs, k=4, use_tfidf=True, max_features=5)
    assert M.shape[1] <= 5


def test_fitted_vectorizer_reuse_gives_same_columns():
    """Transforming test data must reuse the train vocabulary, not refit it.

    Refitting on test data is a real leak and also silently changes the feature
    space, so the shapes would not even line up for a trained model.
    """
    train = ["ACGTACGT", "TTTTTTTT"]
    test = ["ACGTTTTT", "GGGGGGGG"]

    Mtr, vec = kmer_matrix(train, k=3, use_tfidf=True)
    Mte, same = kmer_matrix(test, k=3, fitted_vectorizer=vec)

    assert same is vec
    assert Mte.shape[1] == Mtr.shape[1]
    # A k-mer only present in test ("GGG") must not create a new column.
    assert "GGG" not in vec.vocabulary_


# ---------------------------------------------------------------------------
# one-hot encoding
# ---------------------------------------------------------------------------
def test_one_hot_shape_is_channels_first():
    arr = one_hot_encode("ACGT", length=4)
    assert arr.shape == (4, 4), "shape must be (alphabet, length) for Conv1d"


def test_one_hot_exact_values():
    arr = one_hot_encode("ACGT", length=4, alphabet="ACGT")
    assert np.array_equal(arr, np.eye(4, dtype=np.float32))


def test_one_hot_each_position_is_one_hot():
    arr = one_hot_encode("ACGTACGT", length=8)
    assert np.all(arr.sum(axis=0) == 1.0)


def test_one_hot_pads_short_sequences_with_zeros():
    arr = one_hot_encode("AC", length=5)
    assert arr.shape == (4, 5)
    assert np.all(arr[:, 2:] == 0.0), "padding must be all-zero columns"
    assert arr[:, :2].sum() == 2.0


def test_one_hot_truncates_long_sequences():
    arr = one_hot_encode("ACGTACGT", length=3)
    assert arr.shape == (4, 3)
    assert np.array_equal(arr, one_hot_encode("ACG", length=3))


def test_unknown_base_becomes_all_zero_column():
    """An N must contribute nothing, rather than voting for an arbitrary base."""
    arr = one_hot_encode("ANG", length=3, alphabet="ACGT")
    assert arr[:, 1].sum() == 0.0
    assert arr[DNA_BASES.index("A"), 0] == 1.0
    assert arr[DNA_BASES.index("G"), 2] == 1.0


def test_one_hot_batch_stacks_correctly():
    seqs = ["ACGT", "TGCA", "AAAA"]
    batch = one_hot_batch(seqs, length=4)
    assert batch.shape == (3, 4, 4)
    assert batch.dtype == np.float32
    for i, s in enumerate(seqs):
        assert np.array_equal(batch[i], one_hot_encode(s, 4))


def test_one_hot_is_deterministic():
    a = one_hot_batch(["ACGTACGT"] * 3, length=8)
    b = one_hot_batch(["ACGTACGT"] * 3, length=8)
    assert np.array_equal(a, b)
