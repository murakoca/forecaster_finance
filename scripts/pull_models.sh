#!/usr/bin/env bash
# Gerekli Ollama modellerini çeker. Docker Compose dışında, lokal Ollama
# kurulumunda kullanmak için: ./scripts/pull_models.sh
set -euo pipefail

MODELS=("${OLLAMA_DEFAULT_MODEL:-llama3.1}" "${OLLAMA_JUDGE_MODEL:-llama3.1}")

for model in "${MODELS[@]}"; do
    echo ">> Çekiliyor: $model"
    ollama pull "$model"
done

echo "Tamamlandı. Yüklü modeller:"
ollama list
