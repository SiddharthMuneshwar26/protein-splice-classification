<#
    Run the entire pipeline end to end, in order.

    Usage:
        .\run_all.ps1                 # full run (uses cached downloads/embeddings)
        .\run_all.ps1 -Force          # re-download data and recompute embeddings
        .\run_all.ps1 -SkipTests      # skip the pytest stage

    Every stage is idempotent: downloads and ESM-2 embeddings are cached, so a
    second run is minutes rather than tens of minutes.
#>

[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No virtualenv found at .venv -- falling back to system python." -ForegroundColor Yellow
    $python = "python"
}

# Keep the Hugging Face cache inside the repo so it is easy to find and delete.
$env:HF_HOME = Join-Path $PSScriptRoot ".hf_cache"
$env:PYTHONWARNINGS = "ignore"

$stageNumber = 0
function Invoke-Stage {
    param([string]$Name, [string[]]$Arguments)

    $script:stageNumber++
    Write-Host ""
    Write-Host ("=" * 74) -ForegroundColor Cyan
    Write-Host ("STAGE {0}: {1}" -f $script:stageNumber, $Name) -ForegroundColor Cyan
    Write-Host ("=" * 74) -ForegroundColor Cyan

    $started = Get-Date
    & $python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Stage '$Name' failed with exit code $LASTEXITCODE"
    }
    $elapsed = (Get-Date) - $started
    Write-Host ("-- {0} finished in {1:mm\:ss}" -f $Name, $elapsed) -ForegroundColor DarkGray
}

$overallStart = Get-Date

# 1. Data ---------------------------------------------------------------
$fetchArgs = @("scripts/fetch_data.py")
if ($Force) { $fetchArgs += "--force" }
Invoke-Stage -Name "Fetch public datasets (UniProt, UCI, FASTQ fixtures)" -Arguments $fetchArgs

# 2. Preprocessing CLI demonstration -------------------------------------
Invoke-Stage -Name "Preprocessing pipeline -- protein FASTA" -Arguments @(
    "-m", "src.preprocess",
    "--input", "data/raw/proteins/distinct",
    "--output", "data/processed/proteins_distinct.csv",
    "--kind", "protein",
    "--min-length", "50", "--max-length", "1000",
    "--drop-multi-label", "--k", "3",
    "--report", "reports/preprocess_proteins_qc.json"
)

Invoke-Stage -Name "Preprocessing pipeline -- FASTQ quality filtering" -Arguments @(
    "-m", "src.preprocess",
    "--input", "data/raw/reads/synthetic_reads.fastq",
    "--format", "fastq",
    "--output", "data/processed/reads.csv",
    "--kind", "dna",
    "--min-mean-quality", "25",
    "--report", "reports/preprocess_reads_qc.json"
)

# 3. Protein-family classification ---------------------------------------
$proteinArgs = @("-m", "src.protein_classifier", "--family-set", "all")
if ($Force) { $proteinArgs += "--force-embeddings" }
Invoke-Stage -Name "Protein-family classification (ESM-2 vs k-mer, both splits)" -Arguments $proteinArgs

# 4. Genomic CNN ----------------------------------------------------------
Invoke-Stage -Name "Genomic 1D-CNN, 5-fold stratified CV" -Arguments @("-m", "src.genomic_cnn")

# 5. Statistics -----------------------------------------------------------
Invoke-Stage -Name "statsmodels analysis" -Arguments @("-m", "src.stats_analysis")

# 6. PDB ------------------------------------------------------------------
Invoke-Stage -Name "PDB structure demo (Biopython)" -Arguments @("scripts/pdb_demo.py")

# 7. Tests ----------------------------------------------------------------
if (-not $SkipTests) {
    Invoke-Stage -Name "Offline test suite" -Arguments @("-m", "pytest", "tests", "-q")
}

$total = (Get-Date) - $overallStart
Write-Host ""
Write-Host ("=" * 74) -ForegroundColor Green
Write-Host ("PIPELINE COMPLETE in {0:hh\:mm\:ss}" -f $total) -ForegroundColor Green
Write-Host ("=" * 74) -ForegroundColor Green
Write-Host ""
Write-Host "Results:  reports/*.json, reports/*.md, reports/*.txt"
Write-Host "Figures:  reports/figures/*.png"
