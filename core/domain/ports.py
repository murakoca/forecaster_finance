"""
Ports - Domain'in dış dünyaya açtığı soyut kapılar (Hexagonal Architecture).

Bağımlılık yönü her zaman içe doğrudur: adapters bu portları implemente eder,
core asla adapters'ı import etmez. Bu sayede Ollama yerine yarın başka bir
sağlayıcı (vLLM, OpenAI uyumlu endpoint, vb.) eklemek tek bir adapter
dosyası yazmaktan ibarettir.
"""
from abc import ABC, abstractmethod
from typing import List, Optional

from .entities import Model, Task, InferenceBudget, RunResult


class LLMProviderPort(ABC):
    """LLM çalıştırma sağlayıcısı (örn. Ollama) için soyut arayüz."""

    @abstractmethod
    async def run(
        self, task: Task, model: Model, budget_limit: InferenceBudget
    ) -> RunResult:
        """Verilen bütçe sınırları içinde modeli çalıştırır, RunResult döndürür."""
        ...

    @abstractmethod
    async def list_available_models(self) -> List[str]:
        """Sağlayıcıda şu anda yüklü/erişilebilir modellerin adlarını döndürür."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Sağlayıcının erişilebilir olup olmadığını kontrol eder."""
        ...


class QualityJudgePort(ABC):
    """Üretilen çıktının kalitesini puanlayan ikinci bir değerlendirici (LLM-as-judge)."""

    @abstractmethod
    async def score(self, task: Task, output: str) -> tuple[float, str]:
        """
        (skor, gerekçe) çiftini döndürür.
        skor 0.0-1.0 aralığında, gerekçe kısa bir açıklama metnidir.
        """
        ...


class RunResultRepositoryPort(ABC):
    """Çalıştırma sonuçlarının kalıcı/geçici saklandığı depo için soyut arayüz."""

    @abstractmethod
    async def save(self, result: RunResult) -> None:
        ...

    @abstractmethod
    async def get_by_id(self, result_id: str) -> Optional[RunResult]:
        ...

    @abstractmethod
    async def get_by_task_model(self, task_id: str, model_name: str) -> List[RunResult]:
        ...

    @abstractmethod
    async def get_all_models(self) -> List[str]:
        ...

    @abstractmethod
    async def get_all_tasks(self) -> List[str]:
        ...

    @abstractmethod
    async def list_recent(self, limit: int = 50) -> List[RunResult]:
        ...
