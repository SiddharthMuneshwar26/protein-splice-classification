"""Homology-aware splitting.

Why this module exists
----------------------
The first version of the protein task used an ordinary stratified random split
and scored **macro-F1 = 1.000**.  That is not a result, it is a warning light.
Measuring it directly: 24% of test sequences had a >=0.5 k-mer-Jaccard
neighbour in the training set and 4.7% had a >0.9 near-identical twin.
UniProt's reviewed set contains the same protein from many species -- myoglobin
from dozens of mammals is 85-95% identical -- so a random split puts homologs
of the same protein on both sides and the classifier can score perfectly by
recognising sequences it has effectively already seen.

Exact de-duplication does not fix this: these are not identical strings, they
are homologs, and that is precisely the redundancy that makes the split leak.

The fix used in real work is to cluster at a sequence-identity threshold
(CD-HIT, MMseqs2) and split by cluster.  Neither tool ships as a Python wheel
on Windows, so this module implements the same idea with a k-mer-Jaccard proxy
for identity and single-linkage clustering.  It is an approximation -- k-mer
Jaccard is not alignment identity -- and the README says so.  It is still
enormously better than pretending the random split is valid.

Single linkage is the deliberate choice: if A~B and B~C then all three land in
one cluster, which guarantees that no edge above the threshold ever crosses the
train/test boundary. Average or complete linkage would leave such edges.
"""

from __future__ import annotations

import numpy as np


def kmer_incidence(sequences: list[str], k: int = 5):
    """Sparse binary (n_sequences x n_kmers) presence matrix."""
    from sklearn.feature_extraction.text import CountVectorizer

    docs = [" ".join(s[i : i + k] for i in range(len(s) - k + 1)) for s in sequences]
    vec = CountVectorizer(analyzer="word", token_pattern=r"\S+",
                          lowercase=False, binary=True, dtype=np.int32)
    return vec.fit_transform(docs)


def jaccard_matrix(sequences: list[str], k: int = 5) -> np.ndarray:
    """Dense pairwise k-mer Jaccard similarity.

    Computed as ``|A n B| / (|A| + |B| - |A n B|)`` where the intersection
    comes from a sparse matrix product -- 3000x3000 in about a second, versus
    minutes for the nested-loop version.
    """
    M = kmer_incidence(sequences, k)
    inter = np.asarray((M @ M.T).todense(), dtype=np.float64)
    sizes = np.asarray(M.sum(axis=1)).ravel().astype(np.float64)
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(J, 1.0)
    return J


def cluster_by_identity(sequences: list[str], threshold: float = 0.5,
                        k: int = 5) -> np.ndarray:
    """Single-linkage clusters at a k-mer-Jaccard threshold.

    Returns an integer cluster id per sequence, usable as ``groups`` for
    scikit-learn's ``GroupKFold`` / ``StratifiedGroupKFold``.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    J = jaccard_matrix(sequences, k)
    adj = csr_matrix(J >= threshold)
    n_clusters, labels = connected_components(adj, directed=False)
    return labels


def homology_aware_split(
    sequences: list[str],
    y: np.ndarray,
    *,
    test_size: float = 0.2,
    val_size: float = 0.15,
    threshold: float = 0.5,
    k: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Train/val/test split in which no homology cluster spans two subsets.

    Uses ``StratifiedGroupKFold`` so each subset keeps a roughly balanced class
    mix *and* respects cluster boundaries.  Perfect stratification and perfect
    group separation are not jointly achievable -- groups are indivisible -- so
    the returned ``info`` reports the class balance actually obtained.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    groups = cluster_by_identity(sequences, threshold=threshold, k=k)
    n = len(sequences)

    n_splits = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_pool, test_idx = next(sgkf.split(np.zeros(n), y, groups))

    inner_splits = max(2, int(round(1 / val_size)))
    sgkf2 = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    rel_train, rel_val = next(
        sgkf2.split(np.zeros(len(train_pool)), y[train_pool], groups[train_pool])
    )
    train_idx = train_pool[rel_train]
    val_idx = train_pool[rel_val]

    info = {
        "n_clusters": int(groups.max() + 1),
        "largest_cluster": int(np.bincount(groups).max()),
        "singleton_clusters": int((np.bincount(groups) == 1).sum()),
        "jaccard_threshold": threshold,
        "kmer_k": k,
        "class_balance": {
            "train": np.bincount(y[train_idx], minlength=len(set(y))).tolist(),
            "val": np.bincount(y[val_idx], minlength=len(set(y))).tolist(),
            "test": np.bincount(y[test_idx], minlength=len(set(y))).tolist(),
        },
    }
    return train_idx, val_idx, test_idx, info


def leakage_report(sequences: list[str], train_idx, test_idx, k: int = 5) -> dict:
    """Quantify how much homology crosses a given split.

    This is the diagnostic that should be run on *any* biological split before
    its numbers are believed.
    """
    J = jaccard_matrix(sequences, k)
    sub = J[np.ix_(np.asarray(test_idx), np.asarray(train_idx))]
    best = sub.max(axis=1)
    return {
        "kmer_k": k,
        "median_max_jaccard": float(np.median(best)),
        "p90_max_jaccard": float(np.percentile(best, 90)),
        "p99_max_jaccard": float(np.percentile(best, 99)),
        "frac_test_with_train_neighbour_above_0.3": float((best > 0.3).mean()),
        "frac_test_with_train_neighbour_above_0.5": float((best > 0.5).mean()),
        "frac_test_with_train_neighbour_above_0.9": float((best > 0.9).mean()),
    }
