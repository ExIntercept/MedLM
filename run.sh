#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtualenv..."
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet --upgrade pip
  ./.venv/bin/pip install --quiet -r requirements.txt
fi

if [ ! -f .env ]; then
  echo "No .env found. Copy .env.example to .env and paste your ngrok URL into it."
  exit 1
fi

echo "Starting Medical RAG System on http://127.0.0.1:8600"
# Offline only once the models are in the Hugging Face cache; a first run must download them.
HF_HUB_DIR="${HF_HOME:-$HOME/.cache/huggingface}/hub"
cached=1
for m in models--ncbi--MedCPT-Cross-Encoder models--pritamdeka--S-PubMedBert-MS-MARCO \
         models--ProtectAI--deberta-v3-base-prompt-injection-v2 \
         models--sentence-transformers--all-MiniLM-L6-v2 models--sentence-transformers--all-mpnet-base-v2; do
  [ -d "$HF_HUB_DIR/$m" ] || cached=0
done
if [ "$cached" = 1 ]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
else
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
  echo "First run: downloading the retrieval and detector models (needs internet, a few minutes)..."
fi

# The web app is built locally (frontend/dist is not in git).
if [ ! -f frontend/dist/index.html ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "Building the web app (first run)..."
    (cd frontend && npm ci && npm run build) || echo "WARNING: building the web app failed; the API will start, but run 'npm ci' and 'npm run build' in frontend/ to get the web app." >&2
  else
    echo "WARNING: frontend/dist is missing and npm is not installed: install Node.js, then run 'npm ci' and 'npm run build' in frontend/." >&2
  fi
fi
export NLTK_DATA="${NLTK_DATA:-.nltk_data}"
exec ./.venv/bin/uvicorn src.api.server:app --host 127.0.0.1 --port 8600 --reload
