"""
Ollama LLM Provider Adapter.

Bu adapter, core/domain/ports.py içindeki LLMProviderPort'u gerçek bir
Ollama sunucusuna karşı implemente eder. Domain katmanı bu dosyanın
varlığından habersizdir; sadece LLMProviderPort arayüzünü bilir.

Tasarım kararları:
- httpx.AsyncClient: bağlantı havuzu ile yeniden kullanılır (her istekte yeni client açılmaz).
- asyncio.Semaphore: Ollama'ya aynı anda gidecek istek sayısını sınırlar (GPU/VRAM korumak için).
- Gerçek token sayıları Ollama'nın /api/generate yanıtındaki
  `prompt_eval_count` ve `eval_count` alanlarından okunur (tahmini değil).
- Süre ölçümü gerçek duvar saati (wall-clock) ile yapılır.
"""
from __future__ import annotations

import asyncio
import time
from typing import List

import httpx

from core.domain.entities import Task, Model, InferenceBudget, RunResult, QualityScore
from core.domain.value_objects import TokenCount, Cost, Duration, RetryCount
from core.domain.ports import LLMProviderPort, QualityJudgePort
from core.domain.exceptions import (
    ModelNotAvailableError,
    LLMProviderError,
    LLMTimeoutError,
)
from infrastructure.config import settings
from infrastructure.logging_setup import get_logger

logger = get_logger(__name__)


class OllamaLLMProvider(LLMProviderPort):
    """Ollama /api/generate ve /api/tags uç noktalarını kullanan gerçek sağlayıcı."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        max_concurrent_requests: int | None = None,
        cost_per_1k_input_tokens: float = 0.0,
        cost_per_1k_output_tokens: float = 0.0,
    ) -> None:
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._timeout = timeout_seconds or settings.ollama_request_timeout_seconds
        self._semaphore = asyncio.Semaphore(
            max_concurrent_requests or settings.ollama_max_concurrent_requests
        )
        # Ollama yerel çalıştığında API maliyeti genelde 0'dır (GPU/elektrik hariç);
        # ancak yönetilen/uzak bir Ollama uç noktası ücretlendiriyorsa burada
        # token bazlı maliyet hesaplanabilir.
        self._cost_per_1k_input = cost_per_1k_input_tokens
        self._cost_per_1k_output = cost_per_1k_output_tokens
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get("/api/tags", timeout=5.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_available_models(self) -> List[str]:
        try:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMProviderError("ollama", f"Model listesi alınamadı: {exc}") from exc

        data = resp.json()
        return [m["name"] for m in data.get("models", [])]

    async def run(
        self, task: Task, model: Model, budget_limit: InferenceBudget
    ) -> RunResult:
        options = self._budget_to_ollama_options(budget_limit)
        last_error: Exception | None = None
        attempt = 0
        max_attempts = max(1, budget_limit.retries.count + 1)

        async with self._semaphore:
            start = time.perf_counter()
            while attempt < max_attempts:
                attempt += 1
                try:
                    payload = await self._call_generate(model.name, task.prompt, options)
                    elapsed = time.perf_counter() - start

                    prompt_tokens = int(payload.get("prompt_eval_count", 0))
                    completion_tokens = int(payload.get("eval_count", 0))
                    output_text = payload.get("response", "")

                    actual_budget = InferenceBudget(
                        input_tokens=TokenCount(prompt_tokens or budget_limit.input_tokens.value),
                        output_tokens=TokenCount(completion_tokens),
                        duration=Duration(elapsed),
                        retries=RetryCount(attempt - 1),
                        tool_calls=0,
                        agent_count=budget_limit.agent_count,
                        search_calls=0,
                        gpu_seconds=0.0,
                        api_cost=Cost(self._estimate_cost(prompt_tokens, completion_tokens)),
                    )

                    return RunResult(
                        model=model,
                        task=task,
                        budget=actual_budget,
                        # Geçici placeholder kalite; gerçek skor judge tarafından
                        # use_case seviyesinde set edilir (bkz. run_evaluation.py).
                        quality=QualityScore(0.0),
                        output=output_text,
                        success=True,
                    )
                except httpx.TimeoutException as exc:
                    last_error = exc
                    logger.warning(
                        "Ollama timeout (deneme %s/%s) model=%s", attempt, max_attempts, model.name
                    )
                    continue
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 404:
                        raise ModelNotAvailableError(
                            model.name, "Ollama modeli bulunamadı (önce 'ollama pull' yapın)"
                        ) from exc
                    last_error = exc
                    logger.warning(
                        "Ollama HTTP hatası (deneme %s/%s): %s", attempt, max_attempts, exc
                    )
                    continue
                except httpx.HTTPError as exc:
                    last_error = exc
                    logger.warning(
                        "Ollama bağlantı hatası (deneme %s/%s): %s", attempt, max_attempts, exc
                    )
                    continue

            elapsed = time.perf_counter() - start
            failed_budget = InferenceBudget(
                input_tokens=budget_limit.input_tokens,
                output_tokens=TokenCount(0),
                duration=Duration(elapsed),
                retries=RetryCount(attempt - 1),
                tool_calls=0,
                agent_count=budget_limit.agent_count,
                search_calls=0,
                gpu_seconds=0.0,
                api_cost=Cost(0.0),
            )
            if isinstance(last_error, httpx.TimeoutException):
                raise LLMTimeoutError("ollama", str(last_error))
            return RunResult(
                model=model,
                task=task,
                budget=failed_budget,
                quality=QualityScore(0.0),
                output="",
                success=False,
                error_message=str(last_error) if last_error else "Bilinmeyen hata",
            )

    async def _call_generate(self, model_name: str, prompt: str, options: dict) -> dict:
        resp = await self._client.post(
            "/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": options,
            },
        )
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _budget_to_ollama_options(budget: InferenceBudget) -> dict:
        """InferenceBudget'ı Ollama'nın anladığı `options` sözlüğüne çevirir."""
        options: dict = {}
        if budget.output_tokens.value > 0:
            options["num_predict"] = budget.output_tokens.value
        return options

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1000.0) * self._cost_per_1k_input
            + (completion_tokens / 1000.0) * self._cost_per_1k_output
        )


class OllamaQualityJudge(QualityJudgePort):
    """
    LLM-as-judge: ayrı (veya aynı) bir Ollama modelinden, üretilen çıktının
    görev talimatına ne kadar uyduğunu 0-1 arasında puanlamasını ister.

    Notlar:
    - Judge çağrısı, asıl çalıştırmanın bütçesine dahil edilmez; ayrı bir
      gözlemlenebilirlik/kalite-kontrol maliyeti olarak ele alınır.
    - Judge'ın yanıtı serbest metin olabileceği için, sayısal skor regex ile
      ayıklanır; ayıklama başarısız olursa nötr (0.5) skor + açıklama döner.
    """

    JUDGE_PROMPT_TEMPLATE = (
        "Aşağıda bir görev talimatı ve bir modelin ürettiği çıktı var.\n"
        "Çıktıyı talimatla ne kadar uyumlu, doğru ve eksiksiz olduğuna göre "
        "0.0 (çok kötü) ile 1.0 (mükemmel) arasında, virgüllü ondalık bir sayı ile puanla.\n"
        "YALNIZCA şu formatta cevap ver:\n"
        "SKOR: <0.0-1.0 arası sayı>\n"
        "GEREKÇE: <tek cümlelik kısa açıklama>\n\n"
        "--- GÖREV TALİMATI ---\n{prompt}\n\n"
        "--- MODEL ÇIKTISI ---\n{output}\n"
    )

    def __init__(
        self,
        client: httpx.AsyncClient,
        judge_model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._client = client
        self._judge_model = judge_model or settings.ollama_judge_model
        self._timeout = timeout_seconds or settings.ollama_request_timeout_seconds

    async def score(self, task: Task, output: str) -> tuple[float, str]:
        if not output.strip():
            return 0.0, "Model boş çıktı üretti."

        prompt = self.JUDGE_PROMPT_TEMPLATE.format(prompt=task.prompt, output=output)
        try:
            resp = await self._client.post(
                "/api/generate",
                json={
                    "model": self._judge_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=httpx.Timeout(self._timeout),
            )
            resp.raise_for_status()
            judge_text = resp.json().get("response", "")
        except httpx.HTTPError as exc:
            logger.warning("Judge çağrısı başarısız oldu, nötr skor kullanılacak: %s", exc)
            return 0.5, f"Judge çağrısı başarısız oldu ({exc}); nötr skor atandı."

        return self._parse_judge_response(judge_text)

    @staticmethod
    def _parse_judge_response(text: str) -> tuple[float, str]:
        import re

        score_match = re.search(r"SKOR\s*:\s*([01](?:\.\d+)?)", text, re.IGNORECASE)
        reason_match = re.search(r"GEREKÇE\s*:\s*(.+)", text, re.IGNORECASE)

        score = 0.5
        if score_match:
            try:
                score = max(0.0, min(1.0, float(score_match.group(1))))
            except ValueError:
                pass

        rationale = reason_match.group(1).strip() if reason_match else text.strip()[:300]
        return score, rationale


class HeuristicQualityJudge(QualityJudgePort):
    """
    LLM çağrısı yapmayan, ucuz/hızlı kalite tahmincisi.
    Ollama erişilemediğinde veya `ollama_enable_judge=False` olduğunda yedek (fallback) olarak kullanılır.
    """

    async def score(self, task: Task, output: str) -> tuple[float, str]:
        if not output.strip():
            return 0.0, "Boş çıktı."
        length_factor = min(len(output) / 500.0, 1.0)
        score = 0.4 + 0.5 * length_factor
        return round(min(score, 1.0), 3), "Heuristik (uzunluk bazlı) skor; gerçek değerlendirme değildir."
