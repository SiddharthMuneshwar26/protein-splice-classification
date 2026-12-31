# Machine learning on protein and genomic sequences: ESM-2 protein family classification and a 1D-CNN for splice junction detection

`protein-splice-classification` is built entirely from free public data.

**In two sentences:** this project takes protein sequences from UniProt and DNA
sequences from a public splice-site dataset, and asks whether a model can
recover biological labels — which protein family a sequence belongs to, and
whether a stretch of DNA contains a splice junction — from the letters alone.
It compares a pretrained protein language model (ESM-2) and a convolutional
neural network against simple k-mer-counting baselines, and reports honestly
where the deep models help, where they do not, and where the evaluation itself
was nearly wrong.

Everything here runs on a single consumer GPU from free data sources. No paid
APIs, no licensed databases, no wet-lab work.

---

## Contents

- [What's actually in here](#whats-actually-in-here)
- [Headline results](#headline-results)
- [The thing that nearly went wrong](#the-thing-that-nearly-went-wrong)
- [Task 1 — protein-family classification](#task-1--protein-family-classification)
- [Task 2 — regulatory-site classification](#task-2--regulatory-site-classification)
- [Statistical analysis](#statistical-analysis)
- [Structure (PDB)](#structure-pdb)
- [Architecture](#architecture)
- [Reproducing this](#reproducing-this)
- [NGS workflow context](#ngs-workflow-context)
- [Limitations](#limitations)

---

## What's actually in here

| Component | File | What it does |
| --- | --- | --- |
| Preprocessing pipeline | `src/preprocess.py` | Biopython FASTA/FASTQ parsing, QC, de-duplication, GC content, amino-acid composition, k-mer and TF-IDF featurisation |
| Dataset assembly | `src/datasets.py` | Raw files → labelled, QC'd, class-balanced frames |
| ESM-2 embeddings | `src/embeddings.py` | Masked mean-pooling over a frozen protein language model, with a keyed disk cache |
| Homology-aware splitting | `src/splits.py` | Sequence-identity clustering and leakage measurement |
| Protein classifier | `src/protein_classifier.py` | Logistic regression + MLP heads, k-mer baseline, two split regimes, learning curve |
| Genomic CNN | `src/genomic_cnn.py` | PyTorch 1D-CNN over one-hot DNA, 5-fold stratified CV, k-mer comparison arm |
| Statistics | `src/stats_analysis.py` | statsmodels logistic regression with p-values; corrected model comparison across CV folds |
| Figures | `src/viz.py` | PCA, UMAP, confusion matrices, CV distributions, filter PWMs |
| Data acquisition | `scripts/fetch_data.py` | UniProt REST, UCI, with exact query URLs recorded |
| Structure demo | `scripts/pdb_demo.py` | Biopython PDB parsing and geometry checks |
| Tests | `tests/` | 95 tests, fully offline |

---

## Headline results

**Protein families — within-clan task** (6 families from 3 Pfam clans, 2442
sequences, homology-aware split, 488 test sequences):

| Model | macro-F1 | Accuracy | macro ROC-AUC |
| --- | ---: | ---: | ---: |
| ESM-2 + MLP | **0.9610** | 0.9611 | 0.9966 |
| k-mer (k=3) TF-IDF + LogReg | 0.9568 | 0.9570 | 0.9959 |
| ESM-2 + LogReg | 0.9508 | 0.9508 | 0.9971 |

**The k-mer baseline essentially ties with ESM-2 here.** That is the honest
result, and it is reported first on purpose.

**Splice junctions** (2990 sequences, 5-fold stratified CV, mean ± SD):

| Model | ROC-AUC | F1 | MCC |
| --- | ---: | ---: | ---: |
| 1D-CNN (one-hot) | **0.9927 ± 0.0033** | **0.9595 ± 0.0081** | **0.9261 ± 0.0150** |
| k-mer (k=4) + gradient boosting | 0.7953 ± 0.0186 | 0.6731 ± 0.0271 | 0.4314 ± 0.0472 |
| k-mer (k=4) + logistic regression | 0.7428 ± 0.0153 | 0.6518 ± 0.0262 | 0.3498 ± 0.0486 |

Here the CNN wins enormously (+0.197 ROC-AUC over the best baseline,
corrected paired p = 6.5 × 10⁻⁵), and
[the statistical analysis explains exactly why](#statistical-analysis).

**Where the protein language model actually earns its keep** — the full-data
comparison above hides it, but shrinking the training set does not:

| Labelled sequences per family | ESM-2 + LogReg | k-mer + LogReg | Gap |
| ---: | ---: | ---: | ---: |
| 5 | **0.8597 ± 0.0075** | 0.6855 ± 0.0501 | **+0.174** |
| 10 | 0.8822 ± 0.0259 | 0.7808 ± 0.0221 | +0.102 |
| 25 | 0.9280 ± 0.0106 | 0.8642 ± 0.0201 | +0.064 |
| 50 | 0.9381 ± 0.0108 | 0.9044 ± 0.0091 | +0.034 |
| 100 | 0.9520 ± 0.0072 | 0.9380 ± 0.0057 | +0.014 |
| 250 | 0.9529 ± 0.0013 | 0.9536 ± 0.0028 | −0.001 |

With five examples per family, ESM-2 embeddings are worth **+0.17 macro-F1**.
By 250 they are worth nothing. This is the result I would actually defend: a
pretrained representation buys you label efficiency, not a higher ceiling.

![Learning curve](reports/figures/protein_learning_curve_within_clan.png)

---

## The thing that nearly went wrong

The first version of the protein task used an ordinary stratified random split
and scored **macro-F1 = 1.0000**. A perfect score is not a result, it is a
warning light, and the obvious suspect was homology leakage: UniProt contains
the same protein from many species, so myoglobin from dozens of mammals is
85–95% identical, and a random split puts near-twins on both sides.

Measuring it rather than guessing, on the random split:

- **24.2%** of test sequences had a >0.5 k-mer-Jaccard neighbour in training
- **4.7%** had a >0.9 near-identical twin

So I built `src/splits.py`: cluster sequences by sequence-identity proxy, then
split by cluster with `StratifiedGroupKFold` so that **no identity cluster ever
spans train and test**. Single-linkage clustering, deliberately, so that if
A~B and B~C all three land together and no above-threshold edge can cross the
boundary. On the new split, leakage measured **0.0% / 0.0%**.

**The score stayed at 1.0000.** My hypothesis was wrong. The six "distinct"
families are not leaking — telling a globin from an ABC transporter is simply
trivial in ESM-2's embedding space, and no split design makes an easy task
hard.

That is why this repo has a second, harder protein task. The `within_clan` set
uses six families drawn from only three Pfam *clans* — groups of families that
are genuine structural relatives:

| Clan | Families | What must be distinguished |
| --- | --- | --- |
| CL0016 | PF00069 vs PF07714 | serine/threonine vs tyrosine kinase domain |
| CL0063 | PF00106 vs PF13561 | two short-chain dehydrogenase families |
| CL0015 | PF00083 vs PF07690 | sugar transporter vs general MFS transporter |

That task scores 0.95, not 1.00, and is the one the headline table reports.

**Both split regimes are still run and reported for both tasks**, because the
gap between them is informative in itself. Reporting only the random-split
numbers would be misleading; reporting only the homology-aware ones would hide
the size of the effect.

---

## Task 1 — protein-family classification

### Data

- **Source:** UniProtKB REST API, `reviewed:true` (manually curated SwissProt
  entries only), filtered by Pfam cross-reference and sequence length.
- **Downloaded:** 2026-12-28. Exact query URLs for every family are recorded in
  [`data/README.md`](data/README.md).
- **Query shape:** `(xref:pfam-<ID>) AND (reviewed:true) AND (length:[50 TO 1000])`

The length bound is in the query rather than applied afterwards, so the
download matches the QC and the counts in `data/README.md` describe what is
actually on disk.

### Preprocessing

QC runs in a fixed, documented order and reports what each step removed. For
the within-clan set:

| QC step | Records |
| --- | ---: |
| Input records | 6934 |
| Dropped: ambiguous residues (X/B/Z/J/U/O) | 14 |
| Dropped: exact duplicate sequence | 546 |
| Dropped: assigned to >1 family | 62 |
| **Retained** (then balanced to 407/family) | **2442** |

Two of those steps deserve comment:

- **546 exact duplicates.** The same protein sequence appears under multiple
  accessions. Leaving them in would put identical strings on both sides of a
  split.
- **62 sequences assigned to more than one family.** Multi-domain proteins
  genuinely belong to several families. Keeping them would make the
  "single-label classification" framing a lie, so they are removed rather than
  arbitrarily assigned.

Classes are then balanced to the smallest surviving family. This is a choice
made for interpretability of macro-F1, not realism — see
[Limitations](#limitations).

### Model

- **Embeddings:** `facebook/esm2_t12_35M_UR50D` (12 layers, 480-dim, 35M
  parameters), frozen. Final hidden states are **mean-pooled over real residue
  positions only** — padding and the `[CLS]`/`[EOS]` tokens are masked out.
  Embeddings are cached to disk keyed by the exact sequence-id list.
- **Heads:** scikit-learn logistic regression; and a PyTorch MLP (256→64,
  dropout 0.3, AdamW, early stopping on validation loss with best-weight
  restore).
- **Baseline:** 3-mer counts → TF-IDF (≈8000 features) → logistic regression.
  The vectoriser is fitted on **training data only**.
- **Split:** stratified 65/15/20 train/val/test, under both regimes described
  above.

### Results — within-clan task, homology-aware split

Per-family one-vs-rest ROC-AUC (ESM-2 + LogReg):

| Family | ROC-AUC |
| --- | ---: |
| PF00069 Ser/Thr kinase (CL0016) | 0.9961 |
| PF07714 Tyr kinase (CL0016) | 0.9963 |
| PF00106 adh_short (CL0063) | 0.9956 |
| PF13561 adh_short_C2 (CL0063) | 0.9961 |
| PF00083 Sugar_tr (CL0015) | 0.9992 |
| PF07690 MFS_1 (CL0015) | 0.9990 |

The errors fall where you would predict: within clans, not across them.

![Confusion matrix](reports/figures/protein_confusion_homology_esm2_mlp_within_clan.png)

### Embedding structure

![PCA](reports/figures/protein_pca_within_clan.png)
![UMAP](reports/figures/protein_umap_within_clan.png)

The first two principal components explain only **36.8%** of the variance and
**31 components** are needed for 90% — the embedding is genuinely
high-dimensional, and the 2-D views are a lossy summary.

**What this does and does not prove:** the clustering shows that ESM-2's
representation space separates these families without ever being told what a
family is, which is a real property of the pretrained model. It does *not*
prove the model understands function, and it does not prove the clusters would
survive on families the model's training data under-represents. PCA and UMAP
here are *figures only* — neither projection is ever fed to a classifier, so
fitting them on all data leaks nothing.

---

## Task 2 — regulatory-site classification

### Data

- **Source:** UCI Machine Learning Repository, *Molecular Biology
  (Splice-junction Gene Sequences)*, 3190 rows.
- **Why this one and not the UCI promoter set:** the promoter dataset has 106
  samples, far too small for a cross-validated CNN — fold-to-fold variance
  would swamp any signal. 3190 is still small but makes a 5-fold comparison
  meaningful.
- **Binary framing:** each row is a 60 bp window. `EI` (exon→intron, donor) and
  `IE` (intron→exon, acceptor) collapse to **junction present**; `N` becomes
  **absent**. Collapsing the three published classes into two is what makes
  this the binary regulatory-site task.

QC removed 15 sequences containing the ambiguity codes `D/N/S/R` and 185 exact
duplicates, leaving **2990** sequences at **55.1% / 44.9%** class balance.

### Model

- **Encoding:** one-hot, 4 channels × 60 positions, channels-first for
  `Conv1d`. A base outside `ACGT` becomes an all-zero column — the honest
  encoding for "unknown", contributing nothing to any convolution rather than
  voting for an arbitrary base.
- **Architecture:** two conv blocks (64 filters × width 9, then 128 × width 5),
  each with batch norm → ReLU → max-pool → dropout 0.4, then a 64-unit dense
  head.
- **Class rebalancing: loss class weights**, not a weighted sampler. The
  imbalance is mild (45/55), so reweighting the loss is sufficient, and unlike
  oversampling it does not duplicate sequences — which keeps the
  de-duplication done in QC meaningful.
- **Validation:** 5-fold stratified CV. Within each fold, an inner validation
  split is carved from the **training** portion for early stopping, so the
  fold's test data is touched exactly once, for scoring. Early-stopping on the
  test fold is a common, badly under-reported leak.

### Results

![CV scores](reports/figures/genomic_cv_scores.png)

Per-fold CNN ROC-AUC: 0.9939, 0.9936, 0.9937, 0.9869, 0.9954 (21–26 epochs
before early stopping).

![Training curves](reports/figures/genomic_training_curves.png)

### Why the CNN wins here but not on proteins

This is the interesting part, and it is not hand-waving — see below.

![Filter PWMs](reports/figures/genomic_filter_pwms.png)

First-layer filters visualised as position-weight matrices. **Caveat:** reading
motifs out of first-layer filters is suggestive at best. A properly grounded
version would use activation-maximising subsequences over real input and
compare against a JASPAR/HOCOMOCO motif database. This project does not do
that, so these panels are illustrative, not evidence.

---

## Statistical analysis

`src/stats_analysis.py` does two things with statsmodels, neither decorative.

### 1. Are splice sites positional motifs?

The hypothesis: the CNN crushes the bag-of-k-mers arm because splice sites are
*positional* — the canonical GT donor and AG acceptor sit at fixed offsets from
the junction — and k-mer frequency features discard position entirely.

A logistic regression on five hand-built features tests it directly:

```
                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------
const          -5.2864      0.461    -11.460      0.000      -6.190      -4.382
gt_donor        5.8098      0.286     20.327      0.000       5.250       6.370
ag_acceptor     6.0731      0.273     22.261      0.000       5.538       6.608
gt_count        0.0087      0.044      0.196      0.845      -0.078       0.095
ag_count       -0.1634      0.036     -4.549      0.000      -0.234      -0.093
gc_content      2.6840      0.619      4.337      0.000       1.471       3.897
```

| Feature | Odds ratio | p |
| --- | ---: | ---: |
| `gt_donor` — GT **at** the junction | 333.6 | 7.4 × 10⁻⁹² |
| `ag_acceptor` — AG **at** the junction | 434.0 | 8.9 × 10⁻¹¹⁰ |
| `gt_count` — GT **anywhere** | 1.009 | 0.845 (n.s.) |
| `ag_count` — AG **anywhere** | 0.849 | 5.4 × 10⁻⁶ |
| `gc_content` | 14.6 | 1.4 × 10⁻⁵ |

And the decisive comparison — refitting with the two positional features
removed:

| Model | McFadden pseudo-R² |
| --- | ---: |
| With positional features | **0.6954** |
| Position-blind counts only | **0.0286** |
| **Attributable to position** | **0.6668** |

Two indicator variables that know *where* a dinucleotide sits carry two-thirds
of the model fit, while counting the same dinucleotide anywhere in the window
is not even significant. That is a quantitative explanation for the CNN's
+0.197 ROC-AUC: a convolution sees position, a bag of k-mers does not.

### 2. Comparing models across CV folds, properly

Paired comparison of per-fold scores, reported two ways:

| Comparison | Metric | Δ | naive p | corrected p | Cohen's d |
| --- | --- | ---: | ---: | ---: | ---: |
| CNN vs k-mer+GBM | ROC-AUC | +0.197 | 1.3 × 10⁻⁵ | 6.5 × 10⁻⁵ | 11.6 |
| CNN vs k-mer+GBM | MCC | +0.495 | 5.6 × 10⁻⁶ | 2.8 × 10⁻⁵ | 14.4 |
| CNN vs k-mer+LogReg | ROC-AUC | +0.250 | 1.5 × 10⁻⁶ | 7.8 × 10⁻⁶ | 19.8 |
| k-mer+GBM vs k-mer+LogReg | ROC-AUC | +0.053 | 2.8 × 10⁻³ | 1.2 × 10⁻² | 2.9 |

The naive paired t-test treats five fold scores as five independent
measurements. They are not — in k-fold CV every pair of training sets overlaps
in roughly (k−2)/(k−1) of their data, so the differences are positively
correlated and the naive standard error is too small. The **corrected** column
applies the Nadeau–Bengio variance correction, which inflates the variance by
`1/k + test_frac/(1 − test_frac)`. The corrected p-values are the ones to
believe. A Wilcoxon signed-rank alternative is also computed, with the note
that at 5 folds its minimum attainable p-value is 0.0625 — it can never reach
p < 0.05, which says something about how little five folds really is.

---

## Structure (PDB)

`scripts/pdb_demo.py` fetches and parses PDB entry **1UBQ** (human ubiquitin,
1.8 Å X-ray) with Biopython.

### What a structure file contains

A PDB (or mmCIF) entry is the **experimentally determined 3-D coordinates** of
every atom in a molecule, plus the metadata needed to interpret them. The
hierarchy Biopython exposes is `Structure → Model → Chain → Residue → Atom`:

- **Model** — one complete coordinate set. X-ray entries have exactly one; NMR
  entries contain many, because NMR yields an ensemble of structures consistent
  with the data rather than a single answer.
- **Chain** — one polypeptide or nucleic acid strand, labelled `A`, `B`, …
  Haemoglobin (4HHB) has four; ubiquitin has one.
- **Residue** — one amino acid, with an insertion code and a hetero-flag that
  distinguishes standard residues from water (`W`) and ligands, ions and
  modified residues (`H_*`).
- **Atom** — element, 3-D coordinate in ångströms, occupancy, and a B-factor
  measuring positional uncertainty.

What it does *not* contain: dynamics, or any guarantee of completeness —
disordered regions that did not diffract are simply **absent**, which is why
`geometry_checks` looks for chain breaks rather than assuming contiguity.

### Verified output

| Quantity | Measured | Expected |
| --- | ---: | --- |
| Standard residues (chain A) | 76 | 76 for ubiquitin ✓ |
| Atoms / waters | 660 / 58 | — |
| Mean consecutive Cα–Cα distance | 3.809 ± 0.020 Å | ~3.8 Å, set by peptide-bond planarity ✓ |
| Chain breaks (Cα–Cα > 4.5 Å) | 0 | fully modelled ✓ |
| Radius of gyration | 12.04 Å | ~12 Å for a 76-residue globular domain ✓ |

Every number is checkable against the literature. The Cα–Cα distance is the
useful one as a parse check: it is a near-universal geometric constant, so if
it came out wrong, the parse would be wrong.

---

## Architecture

```mermaid
flowchart TD
    subgraph acquire["Data acquisition — scripts/fetch_data.py"]
        U["UniProtKB REST API<br/>reviewed + Pfam + length filter"]
        C["UCI splice-junction<br/>3190 rows"]
        Q["Synthetic FASTQ<br/>seeded, for the QC path"]
        P["RCSB PDB<br/>entry 1UBQ"]
    end

    subgraph prep["Preprocessing — src/preprocess.py"]
        PA["Bio.SeqIO parsing<br/>FASTA + FASTQ"]
        QC["QC: length bounds, ambiguous<br/>characters, de-duplication,<br/>multi-label removal"]
        FE["Features: GC content, AA composition,<br/>k-mer counts, TF-IDF, one-hot"]
        PA --> QC --> FE
    end

    subgraph t1["Task 1 — protein families"]
        E["ESM-2 35M, frozen<br/>masked mean-pool over residues"]
        S["Split regimes:<br/>random vs homology-aware"]
        H1["LogReg head"]
        H2["MLP head<br/>early stopping"]
        H3["k-mer TF-IDF baseline"]
        LC["Low-data learning curve"]
        E --> S --> H1 & H2 & H3
        S --> LC
    end

    subgraph t2["Task 2 — splice junctions"]
        OH["One-hot 4 x 60"]
        CV["5-fold stratified CV<br/>inner val split for early stopping"]
        CNN["1D-CNN<br/>2 conv blocks + dense"]
        GB["k-mer + gradient boosting"]
        OH --> CV --> CNN & GB
    end

    subgraph out["Reporting"]
        ST["statsmodels: p-values,<br/>Nadeau-Bengio corrected comparison"]
        FG["Figures: PCA, UMAP, confusion,<br/>CV distribution, filter PWMs"]
        JS["reports/*.json"]
    end

    U --> PA
    C --> PA
    Q --> PA
    FE --> E
    FE --> H3
    FE --> OH
    H1 & H2 & H3 & LC --> JS
    CNN & GB --> ST
    CNN & GB --> JS
    JS --> FG
    P --> PDB["Biopython PDB parser<br/>chains, residues, geometry"]
    PDB --> JS
```

---

## Reproducing this

### Environment

Developed on Windows 11, **Python 3.12.10**, RTX 5080 Laptop GPU (16 GB,
compute capability **sm_120**). That GPU needs a **CUDA 12.8** PyTorch build —
the default PyPI wheel has no sm_120 kernels, and the failure surfaces as a
kernel-launch error deep inside training rather than at import.
`src/config.get_device()` therefore verifies CUDA by running an actual matmul
rather than trusting `torch.cuda.is_available()`, and falls back to CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

CPU-only works fine — ESM-2 35M is small. Install plain `torch==2.11.0`.

### Run

```powershell
.\run_all.ps1              # everything, in order
.\run_all.ps1 -Force       # re-download and recompute embeddings
.\run_all.ps1 -SkipTests
```

On Linux/macOS use the `Makefile` (`make all`, `make help`).

Measured timings on the machine described above (RTX 5080 Laptop, CUDA 12.8):

| Stage | Cold |
| --- | ---: |
| Fetch datasets (UniProt, UCI, FASTQ) | 0:59 |
| Preprocessing CLI (proteins + reads) | 0:14 |
| Protein classification — both family sets, both splits, learning curves | 2:39 |
| Genomic 1D-CNN, 5-fold CV | 0:32 |
| statsmodels analysis | 0:08 |
| PDB demo | 0:01 |
| Test suite | 0:13 |
| **Total (`run_all.ps1 -Force`, nothing cached)** | **4:49** |

**A warm re-run takes about 2 minutes** — downloads and embeddings are cached,
and the embedding cache is keyed by the exact sequence-id list, so changing a QC
filter or the subsample seed invalidates it rather than silently serving stale
vectors.

### Tests

```powershell
pytest tests -q      # 95 tests, ~8 seconds, no network
```

The suite runs entirely offline against tiny fixtures committed under
`data/sample/`: the ESM-2 wrapper is mocked with a stub model, so no checkpoint
is downloaded. CI (`.github/workflows/tests.yml`) runs it on every push with
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so an accidental download
fails loudly rather than passing locally and breaking in CI.

What the tests actually pin down:

- QC drops exactly what it claims, and the drop counts **reconcile** against the
  input count
- de-duplication runs *after* content filters, so a duplicate cannot resurrect
  a rejected sequence
- k-mer counts overlap correctly and total `len(seq) − k + 1`
- one-hot encoding is exactly `eye(4)` for `ACGT`, pads with zero columns,
  truncates, and gives an unknown base an all-zero column
- a test-only k-mer never creates a new feature column (the vectoriser leak)
- **masked mean-pooling is batch-invariant** — the regression test for a real
  bug: padding must not change an embedding
- a 2-epoch CNN trains, weights change, prediction is batch-size invariant, and
  training is reproducible given a seed
- CV folds are stratified, disjoint, and test every sample exactly once
- the homology-aware split puts **no identity cluster on both sides**
- the leakage detector fires on a deliberately leaky split
- MCC exposes majority-class collapse where accuracy would hide it
- the Nadeau–Bengio correction really is more conservative than the naive test

### Determinism

Seeds are fixed in `config.yaml` and applied to Python, NumPy and PyTorch;
cuDNN is set deterministic. Honest caveat: this reproduces the numbers above on
*this* machine. cuDNN determinism is not bit-exact across different GPUs or
driver versions, so another machine may move the last decimal place.

---

## NGS workflow context

Where this project sits relative to a real next-generation-sequencing pipeline:

```
  sequencing  →  QC / trimming  →  alignment or assembly  →  variant or
  (FASTQ)        (FastQC,          (BWA, minimap2,           feature calling
                  Trimmomatic)      STAR → BAM/CRAM)         (GATK, DESeq2 → VCF/counts)
                                                                    ↓
                                                              modelling  ← this repo
```

Being precise about which parts I have actually done:

**Implemented and run here:**
- FASTQ parsing and Phred quality filtering (`Bio.SeqIO`) — on *synthetic*
  reads, see below
- Sequence-level QC: length bounds, ambiguous-base filtering, de-duplication,
  with a reconciling drop report
- Feature engineering: GC content, composition, k-mers, TF-IDF, one-hot
- The **modelling and validation** stage: representation choice, baselines,
  cross-validation design, leakage detection, statistical comparison

**Understood conceptually, not run:**
- **Alignment** (BWA/Bowtie2/STAR) and **assembly**. I can state the difference
  — alignment maps reads to a known reference, assembly reconstructs sequence
  without one, and the choice turns on whether a good reference exists — but I
  have not run either, nor produced or consumed a BAM/CRAM file.
- **Variant calling** and VCF. I have not run GATK or bcftools.
- **RNA-seq quantification** and differential expression (salmon, DESeq2,
  edgeR), including the normalisation and dispersion-estimation steps that make
  count data not-quite-Gaussian.
- **BLAST and profile HMM search** (HMMER). Notably, the Pfam labels this
  project treats as ground truth were themselves produced by HMM search — so
  the "labels" are model output, not experimental fact.
- **Multiple sequence alignment** (MAFFT, Clustal), and the MSA-based inputs
  that structure predictors rely on.

**The FASTQ caveat, stated plainly:** the FASTQ in this repo is *synthetic*,
generated locally with a fixed seed. Real public run files (SRA/ENA) are
hundreds of megabytes, which is not a reasonable test dependency. It is built
so that 20% of reads have low mean quality and ~9% contain an `N`, which makes
the QC drop counts checkable against known ground truth. **No scientific claim
rests on it** — it exercises a code path, nothing more.

---

## Limitations

Read this section before quoting any number above.

**On the data**

1. **The datasets are small.** 2442 and 2990 sequences. Modern NGS work
   involves orders of magnitude more data, and conclusions drawn at this scale
   do not automatically transfer.
2. **The splice-junction dataset is decades old** and is not representative of
   modern sequencing output: 60 bp windows from a 1990s compilation, with no
   read-depth, quality or batch information, and no relationship to how splice
   sites are actually called today.
3. **Curated families are an easier problem than real annotation.** Every
   protein here is a *reviewed* SwissProt entry — manually curated, with a
   confident Pfam assignment. Real annotation deals with fragments,
   mis-predicted ORFs, unreviewed TrEMBL entries and proteins with no close
   characterised relative. Performance here is an upper bound.
4. **The Pfam labels are themselves model output.** They come from profile-HMM
   search, not experiment. Any systematic error in those assignments is
   invisible to this project and would be learned as signal.
5. **Classes are artificially balanced.** Real Pfam families differ in size by
   orders of magnitude; macro-F1 on a balanced set flatters a model relative to
   the real task.
6. **Length filtering is not neutral.** Capping at 1000 residues to fit ESM-2's
   window removes large multi-domain proteins — exactly the hard cases. An
   earlier family choice (leucine-rich repeats) had to be abandoned because the
   filter removed most of it, which is itself evidence that the filter has
   biological teeth.

**On the evaluation**

7. **No held-out external validation set.** Every number comes from a split of
   the same UniProt pull or the same UCI file. There is no independent dataset,
   no temporal holdout, and no second source.
8. **The identity clustering is an approximation.** `src/splits.py` uses k-mer
   Jaccard as a proxy for sequence identity because CD-HIT and MMseqs2 do not
   ship as Python wheels on Windows. k-mer Jaccard is *not* alignment identity;
   a proper pipeline would cluster with MMseqs2 at a stated identity threshold.
   It is a large improvement on a random split, not a substitute for the real
   tool.
9. **Five folds is not many.** Cohen's d values above 10 should be read as
   "clearly different", not taken literally. The Wilcoxon test cannot even
   reach p < 0.05 at n=5.
10. **Hyperparameters were not tuned** in any systematic way, and what little
    choosing happened used validation splits that were reused across the two
    protein tasks. There is no nested cross-validation, so the reported numbers
    carry some optimistic bias from that reuse.

**On the models**

11. **ESM-2 35M is the smallest useful checkpoint.** The 650M and 3B models are
    substantially stronger. Results here are a floor for what protein language
    models can do, chosen to fit 16 GB of consumer VRAM.
12. **Embeddings are frozen; nothing was fine-tuned.** Fine-tuning ESM-2 on the
    task would very likely change the comparison against the k-mer baseline.
13. **The CNN filter visualisations are illustrative, not evidence.** Reading
    motifs from first-layer weights is suggestive at best; no motif-database
    comparison was done.
14. **ESM-2's pretraining corpus overlaps UniProt.** The model was trained on
    UniRef, so it has very plausibly seen these exact sequences during
    pretraining. This is not leakage in the train/test sense — the labels were
    never shown — but it does mean "generalisation to unseen proteins" is not
    what is being measured, and the homology-aware split does nothing to fix it.
    This is the limitation I would raise first in a review of my own work.

**On scope**

15. **No wet-lab validation of anything**, and no claim that any of this is
    biologically actionable.
16. **No structure prediction, no antibody-specific work, no biomarker
    discovery.** The PDB component parses a file and checks its geometry; it
    does not model structure.

---

## License and data provenance

Code in this repository is free to reuse. The data is not mine:

- **UniProtKB** — Creative Commons Attribution 4.0 (CC BY 4.0).
- **UCI Machine Learning Repository** (splice-junction) — see the repository's
  citation policy. Originally donated by G. Towell, M. Noordewier and
  J. Shavlik.
- **RCSB PDB** — public domain.
- **ESM-2** (`facebook/esm2_t12_35M_UR50D`) — MIT license, Meta AI. Lin et al.,
  *Science* 379 (2023).

Exact query URLs and download dates: [`data/README.md`](data/README.md).
