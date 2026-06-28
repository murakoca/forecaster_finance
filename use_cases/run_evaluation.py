"""
Tek bir LLM çalıştırmasını gerçekleştiren, sonucu kalite ile zenginleştiren
ve depoya kaydeden use case.
"""
from __future__ import annotations

import time

from core.domain.ports import LLMProviderPort, RunResultRepositoryPort, QualityJudgePort
from core.domain.entities import Task, Model, InferenceBudget, RunResult
from core.domain.value_objects import QualityScore
from infrastructure.logging_setup import get_logger

logger = get_logger(__name__)


class RunEvaluationUseCase:
    def __init__(
        self,
        provider: LLMProviderPort,
        repo: RunResultRepositoryPort,
        judge: QualityJudgePort | None = None,
    ) -> None:
        self.provider = provider
        self.repo = repo
        self.judge = judge

    async def execute(self, task: Task, model: Model, budget: InferenceBudget) -> RunResult:
        start = time.perf_counter()
        result = await self.provider.run(task, model, budget)

        if result.success and self.judge is not None:
            score, rationale = await self.judge.score(task, result.output)
            result.quality = QualityScore(score)
            result.judge_rationale = rationale
        elif result.success:
            # Judge yoksa, sıfır kalite yerine nötr bir değer atanması daha güvenli
            result.quality = QualityScore(0.5)
            result.judge_rationale = "Kalite değerlendirici (judge) yapılandırılmamış."

        total_elapsed = time.perf_counter() - start
        logger.info(
            "evaluation_completed model=%s task=%s success=%s quality=%.3f duration=%.2fs",
            model.name, task.id, result.success, result.quality.score, total_elapsed,
        )

        await self.repo.save(result)
        return result
