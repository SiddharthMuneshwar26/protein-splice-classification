"""Dataset assembly: raw files on disk -> labelled, QC'd, balanced arrays.

Both tasks go through here so that the protein classifier and the genomic CNN
cannot drift apart in how they clean data.  Every function takes an explicit
``data_dir`` so the offline test suite can point it at ``data/sample/``.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import (
    QCReport,
    SeqRecordLite,
    parse_directory,
    run_qc,
)

# UCI splice.data uses these ambiguity codes at a handful of positions.
SPLICE_AMBIGUOUS = "DNSR"


# ---------------------------------------------------------------------------
# Proteins
# ---------------------------------------------------------------------------
def load_protein_dataset(
    cfg: dict,
    data_dir: str | Path | None = None,
    *,
    balance: bool = True,
    family_set: str | None = None,
) -> tuple[pd.DataFrame, QCReport]:
    """Load every family FASTA, QC it, and return a balanced frame.

    The UniProt REST ``stream`` endpoint ignores the ``size`` parameter, so the
    download is the full reviewed set per family (766-4131 sequences).  We
    subsample **after** QC, with a fixed seed, down to
    ``protein.max_per_family``, and -- when ``balance`` is set -- down to the
    smallest surviving family, so the classes are equal.  Balancing is a choice
    made for clarity of the metric, not realism: see the README's Limitations
    section, because real Pfam families differ in size by orders of magnitude
    and macro-F1 on a balanced set flatters a model relative to the real task.
    """
    cfg_p = cfg["protein"]
    qc = cfg_p["qc"]
    family_set = family_set or cfg_p["default_family_set"]
    root = (
        Path(data_dir)
        if data_dir
        else Path(cfg["paths"]["data_raw"]) / "proteins" / family_set
    )

    records: list[SeqRecordLite] = parse_directory(root, "*.fasta")
    if not records:
        raise FileNotFoundError(f"No FASTA files found in {root}")

    records, report = run_qc(
        records,
        min_length=qc["min_length"],
        max_length=qc["max_length"],
        ambiguous_chars=qc["ambiguous_residues"],
        max_ambiguous_frac=qc["max_ambiguous_frac"],
        deduplicate=True,
        drop_multi_label=qc["drop_multi_family"],
        report=None,
    )

    by_label: dict[str, list[SeqRecordLite]] = {}
    for r in records:
        by_label.setdefault(r.label or "UNKNOWN", []).append(r)

    cap = cfg_p["max_per_family"]
    if balance and by_label:
        cap = min(cap, min(len(v) for v in by_label.values()))

    rng = random.Random(cfg["seed"])
    kept: list[SeqRecordLite] = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: r.id)  # stable before sampling
        if len(group) > cap:
            group = rng.sample(group, cap)
        kept.extend(group)

    report.notes.append(
        f"Subsampled to {cap} sequences per family "
        f"({'balanced to the smallest family' if balance else 'capped'}), seed={cfg['seed']}."
    )
    report.output_count = len(kept)

    frame = pd.DataFrame(
        {
            "id": [r.id for r in kept],
            "label": [r.label for r in kept],
            "sequence": [r.sequence for r in kept],
            "length": [len(r.sequence) for r in kept],
        }
    ).sort_values("id", kind="stable").reset_index(drop=True)

    return frame, report


# ---------------------------------------------------------------------------
# Genomics: UCI splice-junction
# ---------------------------------------------------------------------------
def load_splice_dataset(
    cfg: dict,
    data_path: str | Path | None = None,
) -> tuple[pd.DataFrame, QCReport]:
    """Parse ``splice.data`` into a binary regulatory-site dataset.

    The file is ``class,accession,sequence`` per line, with whitespace padding
    and lower-case letters in places.  Classes ``EI`` (donor site) and ``IE``
    (acceptor site) become the positive class "contains a splice junction";
    ``N`` becomes the negative class.  Collapsing EI and IE is what makes this
    the *binary regulatory-site* task the project claims, rather than the
    3-class problem the file ships as.
    """
    cfg_g = cfg["genomic"]
    qc = cfg_g["qc"]
    path = Path(data_path) if data_path else Path(cfg["paths"]["data_raw"]) / "genomic" / "splice.data"

    pos = set(cfg_g["positive_classes"])
    neg = set(cfg_g["negative_classes"])
    expected_len = cfg_g["sequence_length"]

    raw_rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        cls, acc, seq = parts[0].upper(), parts[1], parts[2].upper()
        raw_rows.append((cls, acc, seq))

    report = QCReport(input_count=len(raw_rows))
    report.notes.append(
        f"Binary framing: {sorted(pos)} -> positive (splice junction present), "
        f"{sorted(neg)} -> negative."
    )

    records: list[SeqRecordLite] = []
    for cls, acc, seq in raw_rows:
        if cls in pos:
            label = "junction"
        elif cls in neg:
            label = "non_junction"
        else:
            continue
        records.append(SeqRecordLite(id=acc, sequence=seq, label=label,
                                     description=f"original_class={cls}"))

    records, report = run_qc(
        records,
        min_length=expected_len,
        max_length=expected_len,
        ambiguous_chars=qc["ambiguous_bases"] if qc["drop_ambiguous"] else "",
        max_ambiguous_frac=0.0,
        deduplicate=qc["deduplicate"],
        drop_multi_label=False,
        report=report,
    )
    report.input_count = len(raw_rows)
    report.output_count = len(records)

    frame = pd.DataFrame(
        {
            "id": [r.id for r in records],
            "label": [r.label for r in records],
            "original_class": [r.description.split("=")[-1] for r in records],
            "sequence": [r.sequence for r in records],
        }
    )
    frame["y"] = (frame["label"] == "junction").astype(int)
    return frame, report


def class_balance(y: np.ndarray) -> dict[int, float]:
    """Fraction of each class, for reporting."""
    vals, counts = np.unique(y, return_counts=True)
    total = counts.sum()
    return {int(v): float(c / total) for v, c in zip(vals, counts)}
