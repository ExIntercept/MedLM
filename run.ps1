$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
    & ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
    & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
}

if (-not (Test-Path ".env")) {
    Write-Error "No .env found. Copy .env.example to .env and configure the model endpoint."
}

Write-Host "Starting Medical RAG System on http://127.0.0.1:8600"
# Offline only once the models are in the Hugging Face cache; a first run must download them.
$hfHub = if ($env:HF_HOME) { Join-Path $env:HF_HOME "hub" } else { Join-Path $HOME ".cache\huggingface\hub" }
$cached = (Test-Path (Join-Path $hfHub "models--ncbi--MedCPT-Cross-Encoder")) -and (Test-Path (Join-Path $hfHub "models--pritamdeka--S-PubMedBert-MS-MARCO"))
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = if ($cached) { "1" } else { "0" } }
if (-not $cached) { Write-Host "First run: downloading the retrieval models (needs internet, a few minutes)..." }
$env:NLTK_DATA = if ($env:NLTK_DATA) { $env:NLTK_DATA } else { ".nltk_data" }
& ".\.venv\Scripts\python.exe" -m uvicorn src.api.server:app --host 127.0.0.1 --port 8600 --reload
