"""Reproducible Biopython preprocessing pipeline, shared by both tasks.

Covers: FASTA/FASTQ parsing, quality control (length bounds, ambiguous
characters, exact de-duplication), and featurisation (GC content, amino-acid
composition, k-mer counts, TF-IDF over k-mers).

Every QC step records how many records it dropped, so the pipeline produces an
auditable :class:`QCReport` rather than a silently shrinking list.  That report
is what a non-ML scientist should read first.

CLI::

    python -m src.preprocess --input data/raw/proteins --output data/processed/proteins.csv
    python -m src.preprocess --input reads.fastq --format fastq --min-mean-quality 20 \
        --output data/processed/reads.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils import gc_fraction

# The 20 standard proteinogenic amino acids, in a fixed order so that the
# composition vector's columns mean the same thing on every run.
STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
DNA_BASES = "ACGT"


# ---------------------------------------------------------------------------
# Records and reports
# ---------------------------------------------------------------------------
@dataclass
class SeqRecordLite:
    """A parsed sequence, decoupled from Biopython's object model."""

    id: str
    sequence: str
    description: str = ""
    label: str | None = None
    mean_quality: float | None = None


@dataclass
class QCReport:
    """How many records each QC step removed, and why."""

    input_count: int = 0
    dropped_too_short: int = 0
    dropped_too_long: int = 0
    dropped_ambiguous: int = 0
    dropped_low_quality: int = 0
    dropped_duplicate: int = 0
    dropped_multi_label: int = 0
    output_count: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def total_dropped(self) -> int:
        return self.input_count - self.output_count

    def as_dict(self) -> dict:
        d = asdict(self)
        d["total_dropped"] = self.total_dropped
        return d

    def to_markdown(self) -> str:
        rows = [
            ("Input records", self.input_count),
            ("Dropped: shorter than min_length", self.dropped_too_short),
            ("Dropped: longer than max_length", self.dropped_too_long),
            ("Dropped: ambiguous characters", self.dropped_ambiguous),
            ("Dropped: mean quality below threshold", self.dropped_low_quality),
            ("Dropped: exact duplicate sequence", self.dropped_duplicate),
            ("Dropped: assigned to >1 family", self.dropped_multi_label),
            ("**Retained**", self.output_count),
        ]
        out = ["| QC step | Records |", "| --- | ---: |"]
        out += [f"| {name} | {count} |" for name, count in rows]
        if self.notes:
            out.append("")
            out += [f"- {n}" for n in self.notes]
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_fasta(path: str | Path, label: str | None = None) -> list[SeqRecordLite]:
    """Parse a FASTA file with ``Bio.SeqIO``."""
    records = []
    for rec in SeqIO.parse(str(path), "fasta"):
        records.append(
            SeqRecordLite(
                id=rec.id,
                sequence=str(rec.seq).upper(),
                description=rec.description,
                label=label,
            )
        )
    return records


def parse_fastq(
    path: str | Path,
    label: str | None = None,
    min_mean_quality: float | None = None,
) -> tuple[list[SeqRecordLite], int]:
    """Parse FASTQ and optionally filter on mean Phred quality.

    Returns ``(records, n_dropped_low_quality)``.  Quality is averaged in Phred
    space, which is the convention most QC tools (FastQC, Trimmomatic) report,
    even though averaging error probabilities would be more principled -- we
    keep the convention so the number is comparable to standard tooling.
    """
    records: list[SeqRecordLite] = []
    dropped = 0
    for rec in SeqIO.parse(str(path), "fastq"):
        quals = rec.letter_annotations.get("phred_quality", [])
        mean_q = float(np.mean(quals)) if quals else None
        if (
            min_mean_quality is not None
            and mean_q is not None
            and mean_q < min_mean_quality
        ):
            dropped += 1
            continue
        records.append(
            SeqRecordLite(
                id=rec.id,
                sequence=str(rec.seq).upper(),
                description=rec.description,
                label=label,
                mean_quality=mean_q,
            )
        )
    return records, dropped


def parse_directory(path: str | Path, pattern: str = "*.fasta") -> list[SeqRecordLite]:
    """Parse every FASTA in a directory, using each file's stem as the label.

    ``PF00042_Globin.fasta`` becomes label ``PF00042_Globin``.
    """
    records: list[SeqRecordLite] = []
    for fp in sorted(Path(path).glob(pattern)):
        records.extend(parse_fasta(fp, label=fp.stem))
    return records


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------
def run_qc(
    records: Sequence[SeqRecordLite],
    *,
    min_length: int = 1,
    max_length: int | None = None,
    ambiguous_chars: str = "",
    max_ambiguous_frac: float = 0.0,
    deduplicate: bool = True,
    drop_multi_label: bool = False,
    report: QCReport | None = None,
) -> tuple[list[SeqRecordLite], QCReport]:
    """Apply QC filters in a fixed, documented order.

    Order matters and is deliberate: length bounds first (cheapest, removes
    fragments and obvious outliers), then ambiguous characters, then exact
    de-duplication, then multi-label removal.  De-duplication runs *after* the
    content filters so that a kept record is never dropped in favour of a
    duplicate that QC would have rejected anyway.

    ``drop_multi_label`` removes any sequence whose identical string appears
    under two different labels.  For the Pfam task this matters a great deal:
    multi-domain proteins are genuinely members of several families, and
    leaving them in would make the "single-label" framing a lie.
    """
    rep = report or QCReport()
    rep.input_count = len(records)

    # 1. length bounds
    stage: list[SeqRecordLite] = []
    for r in records:
        n = len(r.sequence)
        if n < min_length:
            rep.dropped_too_short += 1
        elif max_length is not None and n > max_length:
            rep.dropped_too_long += 1
        else:
            stage.append(r)

    # 2. ambiguous characters
    if ambiguous_chars:
        amb = set(ambiguous_chars.upper())
        kept: list[SeqRecordLite] = []
        for r in stage:
            if not r.sequence:
                rep.dropped_ambiguous += 1
                continue
            frac = sum(1 for c in r.sequence if c in amb) / len(r.sequence)
            if frac > max_ambiguous_frac:
                rep.dropped_ambiguous += 1
            else:
                kept.append(r)
        stage = kept

    # 3. exact de-duplication (first occurrence wins, input order is stable)
    if deduplicate:
        seen: set[str] = set()
        kept = []
        for r in stage:
            if r.sequence in seen:
                rep.dropped_duplicate += 1
            else:
                seen.add(r.sequence)
                kept.append(r)
        stage = kept

    # 4. sequences claimed by more than one label
    if drop_multi_label:
        labels_by_seq: dict[str, set[str]] = {}
        for r in records:  # use the ORIGINAL list: a duplicate under another
            if r.label is not None:  # label is exactly what we want to catch
                labels_by_seq.setdefault(r.sequence, set()).add(r.label)
        kept = []
        for r in stage:
            if len(labels_by_seq.get(r.sequence, set())) > 1:
                rep.dropped_multi_label += 1
            else:
                kept.append(r)
        stage = kept

    rep.output_count = len(stage)
    return stage, rep


# ---------------------------------------------------------------------------
# Featurisation
# ---------------------------------------------------------------------------
def gc_content(sequence: str) -> float:
    """GC fraction in [0, 1] via ``Bio.SeqUtils.gc_fraction``."""
    if not sequence:
        return 0.0
    return float(gc_fraction(sequence))


def aa_composition(sequence: str, alphabet: str = STANDARD_AA) -> np.ndarray:
    """Fraction of each standard amino acid; sums to <= 1 (non-standard
    residues are counted in the denominator but have no column)."""
    if not sequence:
        return np.zeros(len(alphabet), dtype=np.float64)
    counts = Counter(sequence)
    n = len(sequence)
    return np.array([counts.get(a, 0) / n for a in alphabet], dtype=np.float64)


def kmer_counts(sequence: str, k: int, alphabet: str | None = None) -> Counter:
    """Count overlapping k-mers.  If ``alphabet`` is given, k-mers containing
    any character outside it are skipped."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    allowed = set(alphabet) if alphabet else None
    counts: Counter = Counter()
    for i in range(len(sequence) - k + 1):
        kmer = sequence[i : i + k]
        if allowed is not None and not set(kmer) <= allowed:
            continue
        counts[kmer] += 1
    return counts


def kmer_strings(sequences: Iterable[str], k: int) -> list[str]:
    """Render each sequence as space-separated k-mers, so that scikit-learn's
    text vectorisers can be used directly (and their vocabulary handling,
    sublinear TF and IDF weighting come for free)."""
    out = []
    for s in sequences:
        out.append(" ".join(s[i : i + k] for i in range(len(s) - k + 1)))
    return out


def kmer_matrix(
    sequences: Sequence[str],
    k: int,
    *,
    use_tfidf: bool = True,
    max_features: int | None = None,
    fitted_vectorizer=None,
):
    """Build a (n_sequences, n_kmers) matrix.

    Returns ``(matrix, vectorizer)``.  Pass ``fitted_vectorizer`` to transform
    test data with the vocabulary and IDF weights learned on train -- fitting
    the vectoriser on all data before splitting is a real and common leak.
    """
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    docs = kmer_strings(sequences, k)
    if fitted_vectorizer is not None:
        return fitted_vectorizer.transform(docs), fitted_vectorizer

    kwargs = dict(
        analyzer="word",
        token_pattern=r"\S+",
        lowercase=False,
        max_features=max_features,
    )
    vec = TfidfVectorizer(sublinear_tf=True, **kwargs) if use_tfidf else CountVectorizer(**kwargs)
    return vec.fit_transform(docs), vec


def one_hot_encode(
    sequence: str, length: int, alphabet: str = DNA_BASES
) -> np.ndarray:
    """One-hot encode to shape ``(len(alphabet), length)`` -- channels-first,
    which is what ``torch.nn.Conv1d`` expects.

    Sequences shorter than ``length`` are zero-padded on the right; longer ones
    are truncated.  A character outside the alphabet becomes an all-zero
    column, which is the honest encoding for "unknown base": it contributes
    nothing to any convolution rather than voting for an arbitrary base.
    """
    idx = {c: i for i, c in enumerate(alphabet)}
    arr = np.zeros((len(alphabet), length), dtype=np.float32)
    for pos, char in enumerate(sequence[:length]):
        row = idx.get(char)
        if row is not None:
            arr[row, pos] = 1.0
    return arr


def one_hot_batch(
    sequences: Sequence[str], length: int, alphabet: str = DNA_BASES
) -> np.ndarray:
    """Stack of one-hot encodings, shape ``(n, len(alphabet), length)``."""
    return np.stack([one_hot_encode(s, length, alphabet) for s in sequences])


# ---------------------------------------------------------------------------
# Tabular summary
# ---------------------------------------------------------------------------
def records_to_frame(
    records: Sequence[SeqRecordLite],
    *,
    kind: str = "protein",
    k: int | None = None,
) -> pd.DataFrame:
    """Flatten records into a DataFrame of per-sequence descriptive features.

    ``kind="protein"`` adds amino-acid composition columns; ``kind="dna"`` adds
    GC content.  Both get length and, if ``k`` is given, k-mer richness (the
    number of distinct k-mers observed).
    """
    rows = []
    for r in records:
        row: dict = {
            "id": r.id,
            "label": r.label,
            "length": len(r.sequence),
            "sequence": r.sequence,
        }
        if r.mean_quality is not None:
            row["mean_quality"] = r.mean_quality
        if kind == "dna":
            row["gc_content"] = gc_content(r.sequence)
        elif kind == "protein":
            comp = aa_composition(r.sequence)
            for aa, val in zip(STANDARD_AA, comp):
                row[f"aa_{aa}"] = val
        if k is not None:
            row[f"distinct_{k}mers"] = len(kmer_counts(r.sequence, k))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.preprocess",
        description="Parse, QC and featurise biological sequences.",
    )
    p.add_argument("--input", required=True, help="FASTA/FASTQ file, or a directory of FASTA files")
    p.add_argument("--output", required=True, help="Destination CSV for the feature table")
    p.add_argument("--format", choices=["fasta", "fastq", "dir"], default=None,
                   help="Default: inferred from the input path")
    p.add_argument("--kind", choices=["protein", "dna"], default="protein")
    p.add_argument("--min-length", type=int, default=1)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--ambiguous-chars", default=None,
                   help="Default: XBZJUO for protein, N for dna")
    p.add_argument("--max-ambiguous-frac", type=float, default=0.0)
    p.add_argument("--min-mean-quality", type=float, default=None, help="FASTQ only")
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--drop-multi-label", action="store_true")
    p.add_argument("--k", type=int, default=None, help="k for k-mer richness column")
    p.add_argument("--report", default=None, help="Optional path for the QC report JSON")
    p.add_argument("--seed", type=int, default=1337)
    return p


def main(argv: list[str] | None = None) -> int:
    from src.config import set_global_seed

    args = _build_parser().parse_args(argv)
    set_global_seed(args.seed)

    in_path = Path(args.input)
    fmt = args.format
    if fmt is None:
        if in_path.is_dir():
            fmt = "dir"
        elif in_path.suffix.lower() in {".fq", ".fastq"}:
            fmt = "fastq"
        else:
            fmt = "fasta"

    rep = QCReport()
    if fmt == "dir":
        records = parse_directory(in_path)
        rep.notes.append(f"Parsed {len(list(in_path.glob('*.fasta')))} FASTA files from {in_path.name}/")
    elif fmt == "fastq":
        records, dropped_q = parse_fastq(in_path, min_mean_quality=args.min_mean_quality)
        rep.dropped_low_quality = dropped_q
        rep.input_count = len(records) + dropped_q
        if args.min_mean_quality is not None:
            rep.notes.append(f"FASTQ mean-Phred threshold: {args.min_mean_quality}")
    else:
        records = parse_fasta(in_path)

    amb = args.ambiguous_chars
    if amb is None:
        amb = "XBZJUO" if args.kind == "protein" else "N"

    pre_qc = rep.input_count or len(records)
    records, rep = run_qc(
        records,
        min_length=args.min_length,
        max_length=args.max_length,
        ambiguous_chars=amb,
        max_ambiguous_frac=args.max_ambiguous_frac,
        deduplicate=not args.no_dedup,
        drop_multi_label=args.drop_multi_label,
        report=rep,
    )
    rep.input_count = pre_qc  # keep the pre-quality-filter count as the input

    frame = records_to_frame(records, kind=args.kind, k=args.k)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    print(rep.to_markdown())
    print(f"\nWrote {len(frame)} rows x {frame.shape[1]} columns -> {out}")

    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep.as_dict(), indent=2), encoding="utf-8")
        print(f"QC report -> {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
