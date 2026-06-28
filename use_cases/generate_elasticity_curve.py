"""
Bir model+görev kombinasyonu için, farklı bütçe seviyelerinde çalıştırarak
bütçe-kalite eğrisi (ComputeCurve) üreten use case.
"""
from __future__ import annotations

from typing import List

from core.domain.entities import Task, Model, InferenceBudget, ComputeCurve
from core.domain.ports import LLMProviderPort, RunResultRepositoryPort, QualityJudgePort
from use_cases.run_evaluation import RunEvaluationUseCase


class GenerateElasticityCurveUseCase:
    def __init__(
        self,
        provider: LLMProviderPort,
        repo: RunResultRepositoryPort,
        judge: QualityJudgePort | None = None,
    ) -> None:
        self.provider = provider
        self.repo = repo
        self.judge = judge

    async def execute(
        self, task: Task, model: Model, budget_levels: List[InferenceBudget]
    ) -> ComputeCurve:
        run_use_case = RunEvaluationUseCase(self.provider, self.repo, self.judge)
        points = []
        for budget in budget_levels:
            result = await run_use_case.execute(task, model, budget)
            points.append((result.budget, result.quality))
        return ComputeCurve(model=model, task=task, points=points)
