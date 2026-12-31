# protein-splice-classification -- Linux/macOS equivalent of run_all.ps1.
# The project was developed on Windows; this exists so the pipeline is
# runnable on a POSIX machine without translating the PowerShell script.

PYTHON ?= python
export PYTHONWARNINGS = ignore

.PHONY: all data preprocess protein genomic stats pdb test clean clean-cache help

all: data preprocess protein genomic stats pdb test ## Run the whole pipeline

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

data: ## Download datasets (cached; use FORCE=1 to re-download)
	$(PYTHON) scripts/fetch_data.py $(if $(FORCE),--force,)

preprocess: ## Run the preprocessing CLI on proteins and reads
	$(PYTHON) -m src.preprocess \
		--input data/raw/proteins/distinct \
		--output data/processed/proteins_distinct.csv \
		--kind protein --min-length 50 --max-length 1000 \
		--drop-multi-label --k 3 \
		--report reports/preprocess_proteins_qc.json
	$(PYTHON) -m src.preprocess \
		--input data/raw/reads/synthetic_reads.fastq --format fastq \
		--output data/processed/reads.csv --kind dna \
		--min-mean-quality 25 \
		--report reports/preprocess_reads_qc.json

protein: ## Protein-family classification, both family sets and both splits
	$(PYTHON) -m src.protein_classifier --family-set all \
		$(if $(FORCE),--force-embeddings,)

genomic: ## Genomic 1D-CNN with 5-fold stratified CV
	$(PYTHON) -m src.genomic_cnn

stats: ## statsmodels analyses (needs `make genomic` first)
	$(PYTHON) -m src.stats_analysis

pdb: ## Biopython PDB structure demo
	$(PYTHON) scripts/pdb_demo.py

test: ## Offline test suite
	$(PYTHON) -m pytest tests -q

clean: ## Remove generated reports and figures
	rm -rf reports/figures/*.png reports/*.json reports/*.txt reports/*.md
	rm -rf data/processed/*

clean-cache: ## Also remove downloads and cached embeddings (forces a full re-run)
	rm -rf data/raw data/cache .hf_cache
