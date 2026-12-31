# Data sources

All data was downloaded on **2026-12-28** by `python scripts/fetch_data.py`.
Nothing here requires an account, an API key or a licence.
The full downloads are **not committed** (see `.gitignore`); tiny
fixtures under `data/sample/` are, so the test suite runs offline.

## 1. Proteins -- UniProtKB (reviewed / SwissProt), by Pfam family

Queried through the UniProt REST API. Each family's exact URL is below;
paste one into a browser to reproduce the pull. `reviewed:true`
restricts the result to manually curated SwissProt entries.

### Family set `distinct`

| Pfam | Family | Sequences returned | File |
| --- | --- | ---: | --- |
| `PF00042` | Globin | 1183 | `data/raw/proteins/distinct/PF00042_Globin.fasta` |
| `PF00069` | Protein_kinase_domain | 2785 | `data/raw/proteins/distinct/PF00069_Protein_kinase_domain.fasta` |
| `PF00001` | 7tm_1_rhodopsin_GPCR | 1868 | `data/raw/proteins/distinct/PF00001_7tm_1_rhodopsin_GPCR.fasta` |
| `PF00076` | RRM_1 | 1387 | `data/raw/proteins/distinct/PF00076_RRM_1.fasta` |
| `PF00005` | ABC_transporter | 3700 | `data/raw/proteins/distinct/PF00005_ABC_transporter.fasta` |
| `PF00106` | adh_short_SDR | 759 | `data/raw/proteins/distinct/PF00106_adh_short_SDR.fasta` |

Exact query URLs:

- **PF00042** (Globin)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00042%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00069** (Protein_kinase_domain)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00069%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00001** (7tm_1_rhodopsin_GPCR)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00001%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00076** (RRM_1)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00076%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00005** (ABC_transporter)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00005%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00106** (adh_short_SDR)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00106%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```

### Family set `within_clan`

| Pfam | Family | Sequences returned | File |
| --- | --- | ---: | --- |
| `PF00069` | CL0016_Pkinase_Ser_Thr | 2785 | `data/raw/proteins/within_clan/PF00069_CL0016_Pkinase_Ser_Thr.fasta` |
| `PF07714` | CL0016_PK_Tyr | 825 | `data/raw/proteins/within_clan/PF07714_CL0016_PK_Tyr.fasta` |
| `PF00106` | CL0063_adh_short | 759 | `data/raw/proteins/within_clan/PF00106_CL0063_adh_short.fasta` |
| `PF13561` | CL0063_adh_short_C2 | 465 | `data/raw/proteins/within_clan/PF13561_CL0063_adh_short_C2.fasta` |
| `PF00083` | CL0015_Sugar_tr | 480 | `data/raw/proteins/within_clan/PF00083_CL0015_Sugar_tr.fasta` |
| `PF07690` | CL0015_MFS_1 | 1620 | `data/raw/proteins/within_clan/PF07690_CL0015_MFS_1.fasta` |

Exact query URLs:

- **PF00069** (CL0016_Pkinase_Ser_Thr)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00069%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF07714** (CL0016_PK_Tyr)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF07714%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00106** (CL0063_adh_short)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00106%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF13561** (CL0063_adh_short_C2)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF13561%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF00083** (CL0015_Sugar_tr)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF00083%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```
- **PF07690** (CL0015_MFS_1)
  ```
  https://rest.uniprot.org/uniprotkb/stream?query=%28xref%3Apfam-PF07690%29+AND+%28reviewed%3Atrue%29+AND+%28length%3A%5B50+TO+1000%5D%29&format=fasta&compressed=false
  ```


The UniProt query string is `(xref:pfam-<ID>) AND (reviewed:true)`.
Note that UniProt's content changes over time: re-running this on a
later date can return a different number of sequences, which is why the
download date above matters.

## 2. Genomics -- UCI splice-junction gene sequences

- Source: <https://archive.ics.uci.edu/static/public/69/molecular+biology+splice+junction+gene+sequences.zip>
- Rows: **3190** (the documented size is 3190)
- File: `data/raw/genomic/splice.data`

Each row is a class label (`EI`, `IE` or `N`), an accession, and a
60 bp window of DNA centred on the candidate junction. `EI` is an
exon/intron boundary (a donor site), `IE` an intron/exon boundary
(an acceptor site), `N` neither.

**Why this dataset and not the UCI promoter set.** The promoter
dataset has 106 samples, which is far too small for a
cross-validated CNN -- fold-to-fold variance would swamp any
signal. Splice-junction has 3190, which is still small but makes a
5-fold CV comparison meaningful. **Stated limitation:** 3190
samples of 60 bp from a 1990s-era compilation is tiny and dated
relative to modern NGS; see the Limitations section of the main
README.

A small number of positions in this file are the ambiguity codes
`D`, `N`, `S`, `R` rather than `A/C/G/T`. The preprocessing
pipeline drops the affected sequences and reports how many.

## 3. FASTQ -- synthetic

- File: `data/raw/reads/synthetic_reads.fastq` (200 reads x 100 bp)

**This FASTQ is synthetic, generated locally with a fixed seed.**
It is not from a real sequencing run. The reason is practical: the
smallest genuinely public real-run FASTQ files (SRA/ENA) are
hundreds of megabytes, which is not a reasonable dependency for a
test suite. The point of this file is to exercise the FASTQ
parsing and Phred quality-filtering code path in
`src/preprocess.py` on data whose expected behaviour is known:
20% of reads are generated with low mean quality and ~9% contain
an `N`, so the QC report's drop counts can be checked against
ground truth. No scientific claim rests on it.

## 4. PDB

- Entry `1UBQ` is fetched on demand from RCSB by
  `scripts/pdb_demo.py` using Biopython's `PDBList`. It is cached to
  `data/raw/pdb/` and not committed.

## Re-downloading

```powershell
python scripts/fetch_data.py            # uses the cache
python scripts/fetch_data.py --force    # ignores the cache
```
