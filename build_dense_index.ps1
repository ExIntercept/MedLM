# Build the dense (embedding) indexes for hybrid retrieval, on the GPU.
# Stop the MedLM app first (Ctrl+C in its window); Ollama can keep running.
#   .\build_dense_index.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"   # the embedding model is already cached by the app
& $py -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (this will be slow)')"

Write-Host "`n[1/2] Paper corpus (corpus -> chroma_db)"
& $py scripts\index_chroma.py --corpus-dir corpus --chroma-dir chroma_db
if ($LASTEXITCODE -ne 0) { throw "paper index failed" }

if (Test-Path "corpus_app\full_corpus_chunks.csv") {
    Write-Host "`n[2/2] App corpus (corpus_app -> chroma_db_app)"
    & $py scripts\index_chroma.py --corpus-dir corpus_app --chroma-dir chroma_db_app
    if ($LASTEXITCODE -ne 0) { throw "app index failed" }
}
Write-Host "`nDone. Start the app again with .\run.ps1; its log should say '[RAG] Dense index: ... chunks (cosine distance)'."
