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
if [ -d "$HF_HUB_DIR/models--ncbi--MedCPT-Cross-Encoder" ] && [ -d "$HF_HUB_DIR/models--pritamdeka--S-PubMedBert-MS-MARCO" ]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
else
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
  echo "First run: downloading the retrieval models (needs internet, a few minutes)..."
fi
export NLTK_DATA="${NLTK_DATA:-.nltk_data}"
exec ./.venv/bin/uvicorn src.api.server:app --host 127.0.0.1 --port 8600 --reload
