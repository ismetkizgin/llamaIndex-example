#!/usr/bin/env bash
# Ollama container'ını başlatır ve gerekli modelleri indirir.
set -euo pipefail

cd "$(dirname "$0")/.."

LLM_MODEL="${OLLAMA_LLM_MODEL:-llama3.2:3b}"
EMBED_MODEL="${OLLAMA_EMBEDDING_MODEL:-nomic-embed-text}"

echo "→ Ollama container başlatılıyor..."
docker compose up -d ollama

echo "→ Ollama hazır olana kadar bekleniyor..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
  sleep 2
done

echo "→ ${LLM_MODEL} indiriliyor (~2 GB, Docker için önerilen)..."
docker exec corporate-rag-ollama ollama pull "${LLM_MODEL}"

echo "→ ${EMBED_MODEL} indiriliyor..."
docker exec corporate-rag-ollama ollama pull "${EMBED_MODEL}"

echo "✅ Modeller hazır."
docker exec corporate-rag-ollama ollama list
