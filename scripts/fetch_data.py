"""Download every dataset this repo uses, from free public sources.

Nothing here needs an API key, an account or a licence.  Everything is cached
to ``data/raw/`` and re-downloading is skipped unless ``--force`` is given, so
the expensive network step happens exactly once.

Sources
-------
1. **Proteins** -- UniProtKB REST API, reviewed (SwissProt) entries only,
   filtered by Pfam cross-reference.  One FASTA per family.
2. **Genomics** -- UCI Machine Learning Repository, "Molecular Biology
   (Splice-junction Gene Sequences)".
3. **FASTQ** -- a tiny FASTQ is synthesised locally with a fixed seed, because
   every genuinely public FASTQ download of a real run is hundreds of
   megabytes.  This is stated plainly in ``data/README.md``; the FASTQ path in
   the preprocessing pipeline is real code exercised on synthetic reads.

Usage::

    python scripts/fetch_data.py                 # everything
    python scripts/fetch_data.py --only proteins # one source
    python scripts/fetch_data.py --force         # ignore the cache
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ensure_dirs, load_config, set_global_seed  # noqa: E402

USER_AGENT = "protein-splice-classification/0.1 (research project; python-urllib)"

UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb/stream"
UCI_SPLICE_URL = (
    "https://archive.ics.uci.edu/static/public/69/"
    "molecular+biology+splice+junction+gene+sequences.zip"
)


def _get(url: str, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


# ---------------------------------------------------------------------------
# 1. Proteins from UniProt
# ---------------------------------------------------------------------------
def uniprot_query_url(pfam_id: str,
                      min_len: int | None = None,
                      max_len: int | None = None) -> str:
    """Build the exact REST URL used for a family, so it can be pasted into a
    browser and reproduced by anyone.

    The length bound is pushed into the *query* rather than applied after
    download. Two reasons: it halves the bytes transferred from a free public
    API, and it keeps the download consistent with the QC step, so the numbers
    in data/README.md describe what is actually on disk.
    """
    query = f"(xref:pfam-{pfam_id}) AND (reviewed:true)"
    if min_len is not None and max_len is not None:
        query += f" AND (length:[{min_len} TO {max_len}])"
    # NOTE: no `size` parameter. The /stream endpoint returns the complete
    # result set and silently ignores `size` -- including it would imply a cap
    # that is not actually applied. The per-family cap is enforced after QC, in
    # src.datasets.load_protein_dataset, where it is seeded and reproducible.
    params = {
        "query": query,
        "format": "fasta",
        "compressed": "false",
    }
    return f"{UNIPROT_BASE}?{urllib.parse.urlencode(params)}"


def fetch_proteins(cfg: dict, force: bool = False) -> dict:
    """Fetch every family in every family set, into one directory per set."""
    manifest: dict[str, dict] = {}
    for set_name, families in cfg["protein"]["family_sets"].items():
        print(f"  -- family set: {set_name}")
        manifest[set_name] = _fetch_family_set(cfg, set_name, families, force)
    return manifest


def _fetch_family_set(cfg: dict, set_name: str, families: dict,
                      force: bool = False) -> dict:
    out_dir = Path(cfg["paths"]["data_raw"]) / "proteins" / set_name
    out_dir.mkdir(parents=True, exist_ok=True)

    minimum = cfg["protein"]["min_per_family"]
    qc = cfg["protein"]["qc"]

    manifest: dict[str, dict] = {}
    for pfam_id, name in families.items():
        fasta_path = out_dir / f"{pfam_id}_{name}.fasta"
        url = uniprot_query_url(pfam_id, min_len=qc["min_length"],
                                max_len=qc["max_length"])

        if fasta_path.exists() and not force:
            text = fasta_path.read_text(encoding="utf-8")
            n = text.count(">")
            print(f"  [cached] {pfam_id} {name}: {n} sequences")
        else:
            print(f"  [fetch ] {pfam_id} {name} ...", end="", flush=True)
            text = _get(url).decode("utf-8")
            n = text.count(">")
            fasta_path.write_text(text, encoding="utf-8")
            print(f" {n} sequences")
            time.sleep(1.0)  # be polite to a free public API

        if n < minimum:
            raise RuntimeError(
                f"{pfam_id} ({name}) returned only {n} reviewed sequences, "
                f"below min_per_family={minimum}. Pick a different family or "
                f"lower the threshold in config.yaml."
            )

        manifest[pfam_id] = {
            "name": name,
            "query_url": url,
            "file": fasta_path.relative_to(Path(cfg["_repo_root"])).as_posix(),
            "n_sequences": n,
        }
    return manifest


# ---------------------------------------------------------------------------
# 2. Splice-junction data from UCI
# ---------------------------------------------------------------------------
def fetch_splice(cfg: dict, force: bool = False) -> dict:
    out_dir = Path(cfg["paths"]["data_raw"]) / "genomic"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "splice.data"

    if data_path.exists() and not force:
        n = sum(1 for _ in data_path.open(encoding="utf-8") if _.strip())
        print(f"  [cached] splice.data: {n} rows")
    else:
        print("  [fetch ] UCI splice-junction zip ...", end="", flush=True)
        blob = _get(UCI_SPLICE_URL)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = zf.namelist()
            target = next(x for x in names if x.lower().endswith("splice.data"))
            data_path.write_bytes(zf.read(target))
            # keep the .names file too: it documents the D/N/S/R ambiguity codes
            for extra in names:
                if extra.lower().endswith(".names") or extra.lower().endswith(".theory"):
                    (out_dir / Path(extra).name).write_bytes(zf.read(extra))
        n = sum(1 for _ in data_path.open(encoding="utf-8") if _.strip())
        print(f" {n} rows -> {data_path.name}")

    return {
        "name": "UCI Molecular Biology (Splice-junction Gene Sequences)",
        "url": UCI_SPLICE_URL,
        "file": data_path.relative_to(Path(cfg["_repo_root"])).as_posix(),
        "n_rows": n,
    }


# ---------------------------------------------------------------------------
# 3. A small FASTQ to exercise the quality-filtering path
# ---------------------------------------------------------------------------
def make_fastq(cfg: dict, n_reads: int = 200, read_len: int = 100, force: bool = False) -> dict:
    """Synthesise a small FASTQ with a fixed seed.

    Deliberately includes reads that the QC path must reject: some with low
    mean quality, some containing N.  This is SYNTHETIC -- see data/README.md.
    """
    out_dir = Path(cfg["paths"]["data_raw"]) / "reads"
    out_dir.mkdir(parents=True, exist_ok=True)
    fq_path = out_dir / "synthetic_reads.fastq"

    if fq_path.exists() and not force:
        print(f"  [cached] {fq_path.name}")
    else:
        rng = random.Random(cfg["seed"])
        lines = []
        for i in range(n_reads):
            low_q = i % 5 == 0           # 20% of reads are poor quality
            has_n = i % 11 == 0          # ~9% carry an ambiguous base
            seq = "".join(rng.choice("ACGT") for _ in range(read_len))
            if has_n:
                pos = rng.randrange(read_len)
                seq = seq[:pos] + "N" + seq[pos + 1 :]
            centre = 12 if low_q else 36
            quals = [
                max(2, min(41, int(rng.gauss(centre, 4)))) for _ in range(read_len)
            ]
            lines.append(f"@read_{i:04d} synthetic")
            lines.append(seq)
            lines.append("+")
            lines.append("".join(chr(q + 33) for q in quals))
        fq_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"  [build ] {fq_path.name}: {n_reads} reads of {read_len} bp")

    return {
        "name": "Synthetic Illumina-style reads (generated locally, seeded)",
        "file": fq_path.relative_to(Path(cfg["_repo_root"])).as_posix(),
        "n_reads": n_reads,
        "read_length": read_len,
        "synthetic": True,
    }


# ---------------------------------------------------------------------------
# Committed test fixtures
# ---------------------------------------------------------------------------
def build_samples(cfg: dict) -> None:
    """Write the tiny fixtures that the offline pytest suite runs against.

    15 sequences per protein family and 300 splice rows -- enough to exercise
    every code path, small enough to commit without bloating the repo.
    """
    raw = Path(cfg["paths"]["data_raw"])
    sample = Path(cfg["paths"]["data_sample"])
    (sample / "proteins").mkdir(parents=True, exist_ok=True)
    (sample / "genomic").mkdir(parents=True, exist_ok=True)
    (sample / "reads").mkdir(parents=True, exist_ok=True)

    for fasta in sorted((raw / "proteins").rglob("*.fasta")):
        set_name = fasta.parent.name
        dest_dir = sample / "proteins" / set_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        blocks = [b for b in fasta.read_text(encoding="utf-8").split(">") if b.strip()]
        head = ">" + ">".join(blocks[:15])
        (dest_dir / fasta.name).write_text(head, encoding="utf-8")

    splice = raw / "genomic" / "splice.data"
    if splice.exists():
        rows = [r for r in splice.read_text(encoding="utf-8").splitlines() if r.strip()]
        # stratified-ish fixture: take the first 100 of each class
        by_class: dict[str, list[str]] = {}
        for r in rows:
            cls = r.split(",")[0].strip()
            by_class.setdefault(cls, []).append(r)
        keep: list[str] = []
        for cls in sorted(by_class):
            keep.extend(by_class[cls][:100])
        (sample / "genomic" / "splice_sample.data").write_text(
            "\n".join(keep) + "\n", encoding="utf-8"
        )

    fq = raw / "reads" / "synthetic_reads.fastq"
    if fq.exists():
        lines = fq.read_text(encoding="utf-8").splitlines()
        (sample / "reads" / "sample_reads.fastq").write_text(
            "\n".join(lines[: 4 * 40]) + "\n", encoding="utf-8"
        )
    print(f"  sample fixtures -> {sample}")


# ---------------------------------------------------------------------------
# data/README.md
# ---------------------------------------------------------------------------
def write_data_readme(cfg: dict, manifest: dict) -> None:
    root = Path(cfg["_repo_root"])
    today = date.today().isoformat()
    lines = [
        "# Data sources",
        "",
        f"All data was downloaded on **{today}** by `python scripts/fetch_data.py`.",
        "Nothing here requires an account, an API key or a licence.",
        "The full downloads are **not committed** (see `.gitignore`); tiny",
        "fixtures under `data/sample/` are, so the test suite runs offline.",
        "",
        "## 1. Proteins -- UniProtKB (reviewed / SwissProt), by Pfam family",
        "",
        "Queried through the UniProt REST API. Each family's exact URL is below;",
        "paste one into a browser to reproduce the pull. `reviewed:true`",
        "restricts the result to manually curated SwissProt entries.",
        "",
    ]
    prot = manifest.get("proteins", {})
    for set_name, fams in prot.items():
        lines += [
            f"### Family set `{set_name}`",
            "",
            "| Pfam | Family | Sequences returned | File |",
            "| --- | --- | ---: | --- |",
        ]
        for pfam_id, info in fams.items():
            lines.append(
                f"| `{pfam_id}` | {info['name']} | {info['n_sequences']} | `{info['file']}` |"
            )
        lines += ["", "Exact query URLs:", ""]
        for pfam_id, info in fams.items():
            lines.append(f"- **{pfam_id}** ({info['name']})")
            lines.append("  ```")
            lines.append(f"  {info['query_url']}")
            lines.append("  ```")
        lines.append("")
    lines += [
        "",
        "The UniProt query string is `(xref:pfam-<ID>) AND (reviewed:true)`.",
        "Note that UniProt's content changes over time: re-running this on a",
        "later date can return a different number of sequences, which is why the",
        "download date above matters.",
        "",
    ]

    sp = manifest.get("splice")
    if sp:
        lines += [
            "## 2. Genomics -- UCI splice-junction gene sequences",
            "",
            f"- Source: <{sp['url']}>",
            f"- Rows: **{sp['n_rows']}** (the documented size is 3190)",
            f"- File: `{sp['file']}`",
            "",
            "Each row is a class label (`EI`, `IE` or `N`), an accession, and a",
            "60 bp window of DNA centred on the candidate junction. `EI` is an",
            "exon/intron boundary (a donor site), `IE` an intron/exon boundary",
            "(an acceptor site), `N` neither.",
            "",
            "**Why this dataset and not the UCI promoter set.** The promoter",
            "dataset has 106 samples, which is far too small for a",
            "cross-validated CNN -- fold-to-fold variance would swamp any",
            "signal. Splice-junction has 3190, which is still small but makes a",
            "5-fold CV comparison meaningful. **Stated limitation:** 3190",
            "samples of 60 bp from a 1990s-era compilation is tiny and dated",
            "relative to modern NGS; see the Limitations section of the main",
            "README.",
            "",
            "A small number of positions in this file are the ambiguity codes",
            "`D`, `N`, `S`, `R` rather than `A/C/G/T`. The preprocessing",
            "pipeline drops the affected sequences and reports how many.",
            "",
        ]

    fq = manifest.get("fastq")
    if fq:
        lines += [
            "## 3. FASTQ -- synthetic",
            "",
            f"- File: `{fq['file']}` ({fq['n_reads']} reads x {fq['read_length']} bp)",
            "",
            "**This FASTQ is synthetic, generated locally with a fixed seed.**",
            "It is not from a real sequencing run. The reason is practical: the",
            "smallest genuinely public real-run FASTQ files (SRA/ENA) are",
            "hundreds of megabytes, which is not a reasonable dependency for a",
            "test suite. The point of this file is to exercise the FASTQ",
            "parsing and Phred quality-filtering code path in",
            "`src/preprocess.py` on data whose expected behaviour is known:",
            "20% of reads are generated with low mean quality and ~9% contain",
            "an `N`, so the QC report's drop counts can be checked against",
            "ground truth. No scientific claim rests on it.",
            "",
        ]

    lines += [
        "## 4. PDB",
        "",
        f"- Entry `{cfg['pdb']['entry_id']}` is fetched on demand from RCSB by",
        "  `scripts/pdb_demo.py` using Biopython's `PDBList`. It is cached to",
        "  `data/raw/pdb/` and not committed.",
        "",
        "## Re-downloading",
        "",
        "```powershell",
        "python scripts/fetch_data.py            # uses the cache",
        "python scripts/fetch_data.py --force    # ignores the cache",
        "```",
        "",
    ]

    (root / "data" / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  data/README.md written ({today})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch all public datasets.")
    p.add_argument("--only", choices=["proteins", "splice", "fastq", "samples"], default=None)
    p.add_argument("--force", action="store_true", help="Re-download even if cached")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_global_seed(cfg["seed"])

    manifest_path = Path(cfg["paths"]["data_raw"]) / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if args.only in (None, "proteins"):
        print("Proteins (UniProt):")
        manifest["proteins"] = fetch_proteins(cfg, force=args.force)
    if args.only in (None, "splice"):
        print("Genomics (UCI splice-junction):")
        manifest["splice"] = fetch_splice(cfg, force=args.force)
    if args.only in (None, "fastq"):
        print("Reads (synthetic FASTQ):")
        manifest["fastq"] = make_fastq(cfg, force=args.force)
    if args.only in (None, "samples"):
        print("Test fixtures:")
        build_samples(cfg)

    manifest["downloaded_on"] = date.today().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_data_readme(cfg, manifest)
    print(f"\nManifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
