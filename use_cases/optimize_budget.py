"""
Hedef kalite skoruna en düşük maliyetle ulaşacak bütçeyi öneren use case.
"""
from __future__ import annotations

from typing import List

from core.domain.entities import Task, Model, InferenceBudget, QualityScore
from core.domain.ports import LLMProviderPort, RunResultRepositoryPort, QualityJudgePort
from core.domain.services import ElasticityAnalyzer
from core.domain.value_objects import TokenCount, Cost, Duration, RetryCount
from use_cases.generate_elasticity_curve import GenerateElasticityCurveUseCase


DEFAULT_PROBE_BUDGETS: List[tuple] = [
    # (input_tokens, output_tokens, duration_s, retries, tool_calls, agent_count, search_calls, cost)
    (100, 200, 10.0, 0, 0, 1, 0, 0.0),
    (500, 1000, 30.0, 0, 0, 1, 0, 0.0),
    (2000, 4000, 90.0, 0, 0, 1, 0, 0.0),
]


class OptimizeBudgetUseCase:
    def __init__(
        self,
        provider: LLMProviderPort,
        repo: RunResultRepositoryPort,
        judge: QualityJudgePort | None = None,
    ) -> None:
        self.provider = provider
        self.repo = repo
        self.judge = judge

    async def suggest(
        self, task: Task, model: Model, target_quality: QualityScore
    ) -> InferenceBudget:
        budgets = [self._make_budget(*b) for b in DEFAULT_PROBE_BUDGETS]

        curve_use_case = GenerateElasticityCurveUseCase(self.provider, self.repo, self.judge)
        curve = await curve_use_case.execute(task, model, budgets)

        analyzer = ElasticityAnalyzer()
        return analyzer.estimate_required_budget(curve, target_quality)

    @staticmethod
    def _make_budget(
        in_tok: int, out_tok: int, dur: float, ret: int,
        tool: int, agent: int, search: int, cost: float,
    ) -> InferenceBudget:
        return InferenceBudget(
            input_tokens=TokenCount(in_tok),
            output_tokens=TokenCount(out_tok),
            duration=Duration(dur),
            retries=RetryCount(ret),
            tool_calls=tool,
            agent_count=agent,
            search_calls=search,
            gpu_seconds=0.0,
            api_cost=Cost(cost),
        )
