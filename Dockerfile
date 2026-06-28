# --- Build aşaması: bağımlılıkları izole bir katmanda kur ---
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# --- Çalışma aşaması: minimal, sadece gerekli runtime içerir ---
FROM python:3.12-slim

RUN useradd --create-home --shell /bin/bash ibe

WORKDIR /app

COPY --from=builder /root/.local /home/ibe/.local
ENV PATH=/home/ibe/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY . .

RUN chown -R ibe:ibe /app
USER ibe

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/api/v1/health', timeout=3.0)" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
