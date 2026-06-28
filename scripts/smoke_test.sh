#!/usr/bin/env bash
# API ayağa kalktıktan sonra temel akışı uçtan uca doğrulayan basit smoke test.
# Kullanım: ./scripts/smoke_test.sh [BASE_URL]
set -euo pipefail

BASE_URL="${1:-http://localhost:8000}"
API="$BASE_URL/api/v1"

echo "== Health check =="
curl -fsS "$API/health" | python3 -m json.tool

echo -e "\n== Mevcut modeller =="
curl -fsS "$API/models" | python3 -m json.tool

echo -e "\n== Evaluate =="
curl -fsS -X POST "$API/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
        "task_id": "smoke-test-1",
        "prompt": "Türkiye'\''nin başkenti neresidir? Tek kelimeyle cevap ver.",
        "model_name": "llama3.1",
        "input_tokens": 50,
        "output_tokens": 50
      }' | python3 -m json.tool

echo -e "\n== Dashboard =="
curl -fsS "$API/dashboard" | python3 -m json.tool

echo -e "\nSmoke test tamamlandı."
