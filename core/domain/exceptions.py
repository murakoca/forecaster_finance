"""
Domain seviyesinde tip güvenli hatalar.

Bu hatalar presentation katmanında HTTP status kodlarına çevrilir
(bkz. presentation/api/error_handlers.py). Domain, HTTP'nin var
olduğunu bilmemeli; bu yüzden burada sadece anlamlı, isimli
exception sınıfları tanımlanır.
"""


class DomainError(Exception):
    """Tüm domain hatalarının ortak atası."""


class InvalidBudgetError(DomainError):
    """Bütçe parametreleri geçersiz (negatif değer, mantıksız aralık vb.)."""


class ModelNotAvailableError(DomainError):
    """İstenen LLM modeli sağlayıcıda (Ollama) bulunamadı veya çekilemedi."""

    def __init__(self, model_name: str, detail: str = ""):
        self.model_name = model_name
        self.detail = detail
        super().__init__(f"Model bulunamadı/erişilemiyor: {model_name}. {detail}".strip())


class LLMProviderError(DomainError):
    """LLM sağlayıcı çağrısı sırasında oluşan genel hata (timeout, bağlantı vb.)."""

    def __init__(self, provider: str, detail: str = ""):
        self.provider = provider
        self.detail = detail
        super().__init__(f"LLM sağlayıcı hatası ({provider}): {detail}")


class LLMTimeoutError(LLMProviderError):
    """LLM çağrısı belirlenen süre içinde tamamlanamadı."""


class BudgetExceededError(DomainError):
    """Çalıştırma, tanımlı bütçe sınırlarını aştı."""

    def __init__(self, detail: str = ""):
        self.detail = detail
        super().__init__(f"Bütçe sınırı aşıldı: {detail}")


class CurveDataInsufficientError(DomainError):
    """Elastikiyet eğrisi/optimizasyon için yetersiz veri noktası."""


class RunResultNotFoundError(DomainError):
    """Belirtilen kriterlere uyan RunResult bulunamadı."""
