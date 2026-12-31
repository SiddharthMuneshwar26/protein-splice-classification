"""Shared fixtures.

Every test in this suite runs **offline** against the tiny fixtures committed
under ``data/sample/``.  Nothing here downloads a dataset or a model
checkpoint, which is what lets the GitHub Actions workflow run on every push.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def sample_dir(cfg) -> Path:
    p = Path(cfg["paths"]["data_sample"])
    if not p.exists():
        pytest.skip("data/sample/ missing -- run scripts/fetch_data.py --only samples")
    return p


@pytest.fixture(scope="session")
def sample_protein_dir(sample_dir, cfg) -> Path:
    p = sample_dir / "proteins" / cfg["protein"]["default_family_set"]
    if not any(p.glob("*.fasta")):
        pytest.skip("no sample FASTA files")
    return p


@pytest.fixture(scope="session")
def sample_splice_file(sample_dir) -> Path:
    p = sample_dir / "genomic" / "splice_sample.data"
    if not p.exists():
        pytest.skip("no sample splice data")
    return p


@pytest.fixture(scope="session")
def sample_fastq(sample_dir) -> Path:
    p = sample_dir / "reads" / "sample_reads.fastq"
    if not p.exists():
        pytest.skip("no sample FASTQ")
    return p
