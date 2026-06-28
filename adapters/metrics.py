"""
Prometheus metrik dışa aktarımı.

`/metrics` endpoint'i presentation/api/routes.py içinde sunulur;
bu modül sadece metrik tanımlarını ve kaydetme yardımcı fonksiyonlarını içerir.
"""
from prometheus_client import Counter, Histogram

EVALUATION_REQUESTS_TOTAL = Counter(
    "ibe_evaluation_requests_total",
    "Toplam /evaluate isteği sayısı",
    ["model", "success"],
)

EVALUATION_DURATION_SECONDS = Histogram(
    "ibe_evaluation_duration_seconds",
    "Bir değerlendirme çalıştırmasının süresi (saniye)",
    ["model"],
)

EVALUATION_COST_USD = Histogram(
    "ibe_evaluation_cost_usd",
    "Bir değerlendirme çalıştırmasının tahmini maliyeti (USD)",
    ["model"],
)

EVALUATION_QUALITY_SCORE = Histogram(
    "ibe_evaluation_quality_score",
    "Değerlendirme kalite skoru dağılımı (0-1)",
    ["model"],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

LLM_PROVIDER_ERRORS_TOTAL = Counter(
    "ibe_llm_provider_errors_total",
    "LLM sağlayıcı (Ollama) hatalarının toplam sayısı",
    ["error_type"],
)


def record_evaluation(model: str, success: bool, duration_s: float, cost_usd: float, quality: float) -> None:
    EVALUATION_REQUESTS_TOTAL.labels(model=model, success=str(success)).inc()
    EVALUATION_DURATION_SECONDS.labels(model=model).observe(duration_s)
    EVALUATION_COST_USD.labels(model=model).observe(cost_usd)
    EVALUATION_QUALITY_SCORE.labels(model=model).observe(quality)


def record_provider_error(error_type: str) -> None:
    LLM_PROVIDER_ERRORS_TOTAL.labels(error_type=error_type).inc()
