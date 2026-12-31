"""QC behaviour: each filter must drop exactly what it claims to drop."""

from __future__ import annotations

import pytest

from src.preprocess import (
    QCReport,
    SeqRecordLite,
    parse_fasta,
    parse_fastq,
    run_qc,
)


def rec(seq: str, rid: str = "x", label: str | None = None) -> SeqRecordLite:
    return SeqRecordLite(id=rid, sequence=seq, label=label)


# ---------------------------------------------------------------------------
# length bounds
# ---------------------------------------------------------------------------
def test_length_filter_drops_short_and_long():
    records = [rec("AAA", "short"), rec("A" * 10, "ok"), rec("A" * 100, "long")]
    kept, report = run_qc(records, min_length=5, max_length=50)

    assert [r.id for r in kept] == ["ok"]
    assert report.dropped_too_short == 1
    assert report.dropped_too_long == 1
    assert report.input_count == 3
    assert report.output_count == 1
    assert report.total_dropped == 2


def test_length_bounds_are_inclusive():
    records = [rec("A" * 5, "at_min"), rec("A" * 50, "at_max")]
    kept, _ = run_qc(records, min_length=5, max_length=50)
    assert len(kept) == 2, "min_length and max_length must be inclusive bounds"


# ---------------------------------------------------------------------------
# ambiguous characters
# ---------------------------------------------------------------------------
def test_ambiguous_residues_dropped_at_zero_tolerance():
    records = [rec("ACDEFG", "clean"), rec("ACDXFG", "has_X"),
               rec("ACDEFB", "has_B")]
    kept, report = run_qc(records, ambiguous_chars="XBZJUO", max_ambiguous_frac=0.0)

    assert [r.id for r in kept] == ["clean"]
    assert report.dropped_ambiguous == 2


def test_ambiguous_fraction_tolerance_is_respected():
    # 1 X in 10 residues = 0.1, which is allowed at a 0.2 threshold.
    records = [rec("ACDEFGHIKX", "one_x"), rec("ACDXXXXXXX", "many_x")]
    kept, report = run_qc(records, ambiguous_chars="X", max_ambiguous_frac=0.2)

    assert [r.id for r in kept] == ["one_x"]
    assert report.dropped_ambiguous == 1


def test_dna_ambiguity_codes():
    records = [rec("ACGTACGT", "clean"), rec("ACGTNCGT", "has_N"),
               rec("ACGTDCGT", "has_D")]
    kept, report = run_qc(records, ambiguous_chars="DNSR")
    assert [r.id for r in kept] == ["clean"]
    assert report.dropped_ambiguous == 2


# ---------------------------------------------------------------------------
# de-duplication
# ---------------------------------------------------------------------------
def test_exact_duplicates_removed_first_occurrence_kept():
    records = [rec("ACDEFG", "first"), rec("ACDEFG", "second"),
               rec("GGGGGG", "other")]
    kept, report = run_qc(records, deduplicate=True)

    assert [r.id for r in kept] == ["first", "other"]
    assert report.dropped_duplicate == 1


def test_dedup_can_be_disabled():
    records = [rec("ACDEFG", "a"), rec("ACDEFG", "b")]
    kept, report = run_qc(records, deduplicate=False)
    assert len(kept) == 2
    assert report.dropped_duplicate == 0


def test_dedup_runs_after_content_filters():
    """A duplicate of a sequence that QC rejects must not resurrect it.

    Both records hold the same ambiguous sequence; after the ambiguous filter
    neither survives, so de-duplication has nothing to do and must not report a
    duplicate drop.
    """
    records = [rec("ACDXFG", "a"), rec("ACDXFG", "b")]
    kept, report = run_qc(records, ambiguous_chars="X", deduplicate=True)

    assert kept == []
    assert report.dropped_ambiguous == 2
    assert report.dropped_duplicate == 0


# ---------------------------------------------------------------------------
# multi-label removal
# ---------------------------------------------------------------------------
def test_multi_label_sequences_dropped():
    """A sequence appearing under two family labels is not single-label data."""
    records = [
        rec("AAAAAA", "shared", label="famA"),
        rec("AAAAAA", "shared_again", label="famB"),
        rec("CCCCCC", "unique", label="famA"),
    ]
    kept, report = run_qc(records, deduplicate=True, drop_multi_label=True)

    assert [r.id for r in kept] == ["unique"]
    assert report.dropped_multi_label == 1
    assert report.dropped_duplicate == 1


def test_same_sequence_same_label_is_not_multi_label():
    records = [
        rec("AAAAAA", "a", label="famA"),
        rec("AAAAAA", "b", label="famA"),
        rec("CCCCCC", "c", label="famA"),
    ]
    kept, report = run_qc(records, deduplicate=True, drop_multi_label=True)
    assert report.dropped_multi_label == 0
    assert len(kept) == 2


# ---------------------------------------------------------------------------
# report accounting
# ---------------------------------------------------------------------------
def test_report_counts_reconcile():
    """Every input must be either retained or counted in exactly one drop bucket."""
    records = [
        rec("AA", "too_short", label="a"),
        rec("A" * 200, "too_long", label="a"),
        rec("ACDXFG", "ambiguous", label="a"),
        rec("ACDEFG", "keep1", label="a"),
        rec("ACDEFG", "dup", label="a"),
        rec("GGGGGG", "keep2", label="a"),
    ]
    kept, r = run_qc(records, min_length=3, max_length=100,
                     ambiguous_chars="X", deduplicate=True)

    accounted = (r.dropped_too_short + r.dropped_too_long + r.dropped_ambiguous
                 + r.dropped_duplicate + r.dropped_multi_label
                 + r.dropped_low_quality + r.output_count)
    assert accounted == r.input_count
    assert len(kept) == r.output_count


def test_report_markdown_renders():
    _, r = run_qc([rec("ACDEFG")], min_length=1)
    md = r.to_markdown()
    assert "| QC step | Records |" in md
    assert "Retained" in md


# ---------------------------------------------------------------------------
# parsing real fixtures
# ---------------------------------------------------------------------------
def test_parse_sample_fasta(sample_protein_dir):
    files = sorted(sample_protein_dir.glob("*.fasta"))
    assert files, "fixtures missing"
    records = parse_fasta(files[0], label="test")

    assert len(records) > 0
    assert all(r.label == "test" for r in records)
    assert all(r.sequence == r.sequence.upper() for r in records)
    assert all(len(r.sequence) > 0 for r in records)


def test_parse_fastq_quality_filter(sample_fastq):
    """The synthetic FASTQ has known low-quality reads; filtering must bite."""
    all_reads, dropped_none = parse_fastq(sample_fastq)
    assert dropped_none == 0
    assert len(all_reads) > 0
    assert all(r.mean_quality is not None for r in all_reads)

    kept, dropped = parse_fastq(sample_fastq, min_mean_quality=25.0)
    assert dropped > 0, "the fixture is seeded to contain low-quality reads"
    assert len(kept) + dropped == len(all_reads)
    assert all(r.mean_quality >= 25.0 for r in kept)


def test_fastq_quality_threshold_monotonic(sample_fastq):
    counts = []
    for threshold in (0.0, 20.0, 30.0, 40.0):
        kept, _ = parse_fastq(sample_fastq, min_mean_quality=threshold)
        counts.append(len(kept))
    assert counts == sorted(counts, reverse=True), (
        "raising the quality threshold must never keep more reads"
    )
