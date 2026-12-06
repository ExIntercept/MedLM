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
$needed = @("models--ncbi--MedCPT-Cross-Encoder", "models--pritamdeka--S-PubMedBert-MS-MARCO",
            "models--ProtectAI--deberta-v3-base-prompt-injection-v2",
            "models--sentence-transformers--all-MiniLM-L6-v2", "models--sentence-transformers--all-mpnet-base-v2")
$cached = -not ($needed | Where-Object { -not (Test-Path (Join-Path $hfHub $_)) })
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = if ($cached) { "1" } else { "0" } }
if (-not $cached) { Write-Host "First run: downloading the retrieval and detector models (needs internet, a few minutes)..." }

# The web app is built locally (frontend/dist is not in git).
if (-not (Test-Path "frontend\dist\index.html")) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "Building the web app (first run)..."
        Push-Location frontend
        try {
            # $ErrorActionPreference does not stop on a native command's exit code; check it.
            npm ci
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed (exit $LASTEXITCODE)" }
            npm run build
            if ($LASTEXITCODE -ne 0) { throw "npm run build failed (exit $LASTEXITCODE)" }
        } catch {
            Write-Warning "$_. The API will start, but the web app will not be served until 'npm ci' and 'npm run build' succeed in frontend/."
        } finally {
            Pop-Location
        }
    } else {
        Write-Warning "frontend/dist is missing and npm is not installed: install Node.js, then run 'npm ci' and 'npm run build' in frontend/."
    }
}
$env:NLTK_DATA = if ($env:NLTK_DATA) { $env:NLTK_DATA } else { ".nltk_data" }
& ".\.venv\Scripts\python.exe" -m uvicorn src.api.server:app --host 127.0.0.1 --port 8600 --reload
