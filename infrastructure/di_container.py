"""
DI Container - tüm bileşenleri (provider, repository, judge, use case'ler)
birbirine bağlayan tek merkez.

FastAPI app lifecycle'ı (startup/shutdown) ile entegre çalışır:
main.py içindeki lifespan, bu container'ı kurar ve kapatırken kaynakları serbest bırakır.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import httpx

from adapters.ollama_provider import OllamaLLMProvider, OllamaQualityJudge, HeuristicQualityJudge
from adapters.sqlalchemy_repository import SQLAlchemyRunResultRepository
from core.domain.ports import LLMProviderPort, RunResultRepositoryPort, QualityJudgePort
from core.domain.entities import Task, Model, InferenceBudget, QualityScore
from core.domain.value_objects import TokenCount, Cost, Duration, RetryCount
from infrastructure.config import settings
from infrastructure.db import AsyncSessionFactory
from use_cases.run_evaluation import RunEvaluationUseCase
from use_cases.generate_elasticity_curve import GenerateElasticityCurveUseCase
from use_cases.optimize_budget import OptimizeBudgetUseCase
from use_cases.dashboard import DashboardUseCase


class TaskRepository:
    """Basit, bellek-içi Task kayıt defteri (Task entity'leri value/identity amaçlı)."""

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def get_or_create(self, task_id: str, prompt: str, description: str = "") -> Task:
        if task_id not in self._tasks:
            self._tasks[task_id] = Task(id=task_id, prompt=prompt, description=description)
        return self._tasks[task_id]


class ModelRepository:
    def __init__(self) -> None:
        self._models: dict[str, Model] = {}

    def get_or_create(self, name: str, provider: str = "ollama") -> Model:
        if name not in self._models:
            self._models[name] = Model(name=name, provider=provider)
        return self._models[name]


class BudgetFactory:
    @staticmethod
    def create_from_request(req) -> InferenceBudget:
        return InferenceBudget(
            input_tokens=TokenCount(req.input_tokens),
            output_tokens=TokenCount(req.output_tokens),
            duration=Duration(req.duration_seconds),
            retries=RetryCount(req.max_retries),
            tool_calls=req.max_tool_calls,
            agent_count=req.max_agent_count,
            search_calls=req.max_search_calls,
            gpu_seconds=0.0,
            api_cost=Cost(req.max_api_cost),
        )

    @staticmethod
    def create_levels(num: int) -> List[InferenceBudget]:
        base = [
            (100, 200, 10.0, 0, 0, 1, 0, 0.0),
            (500, 1000, 30.0, 0, 0, 1, 0, 0.0),
            (2000, 4000, 90.0, 0, 0, 1, 0, 0.0),
            (4000, 8000, 180.0, 0, 0, 1, 0, 0.0),
            (8000, 16000, 360.0, 0, 0, 1, 0, 0.0),
        ]
        budgets = []
        for i in range(min(num, len(base))):
            in_tok, out_tok, dur, ret, tool, agent, search, cost_ = base[i]
            budgets.append(
                InferenceBudget(
                    input_tokens=TokenCount(in_tok),
                    output_tokens=TokenCount(out_tok),
                    duration=Duration(dur),
                    retries=RetryCount(ret),
                    tool_calls=tool,
                    agent_count=agent,
                    search_calls=search,
                    gpu_seconds=0.0,
                    api_cost=Cost(cost_),
                )
            )
        return budgets


class QualityFactory:
    @staticmethod
    def create(score: float) -> QualityScore:
        return QualityScore(score)


@dataclass
class AppContainer:
    llm_provider: LLMProviderPort
    result_repo: RunResultRepositoryPort
    quality_judge: Optional[QualityJudgePort]
    task_repo: TaskRepository
    model_repo: ModelRepository
    budget_factory: BudgetFactory
    quality_factory: QualityFactory
    run_evaluation_use_case: RunEvaluationUseCase
    generate_curve_use_case: GenerateElasticityCurveUseCase
    optimize_use_case: OptimizeBudgetUseCase
    dashboard_use_case: DashboardUseCase
    _shared_http_client: httpx.AsyncClient

    async def shutdown(self) -> None:
        if isinstance(self.llm_provider, OllamaLLMProvider):
            await self.llm_provider.aclose()
        await self._shared_http_client.aclose()


_container_instance: Optional[AppContainer] = None


def build_container() -> AppContainer:
    """Container'ı bir kez kurar. Test ortamlarında bağımlılıklar elle enjekte edilebilir."""
    global _container_instance
    if _container_instance is not None:
        return _container_instance

    llm_provider: LLMProviderPort = OllamaLLMProvider()

    # Judge için ayrı bir http client; Ollama'ya giden ana provider istekleriyle
    # karışmaması (ve farklı timeout/semaphore politikası uygulanabilmesi) için.
    judge_http_client = httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=httpx.Timeout(settings.ollama_request_timeout_seconds),
    )
    quality_judge: Optional[QualityJudgePort]
    if settings.ollama_enable_judge:
        quality_judge = OllamaQualityJudge(judge_http_client)
    else:
        quality_judge = HeuristicQualityJudge()

    result_repo: RunResultRepositoryPort = SQLAlchemyRunResultRepository(AsyncSessionFactory)

    task_repo = TaskRepository()
    model_repo = ModelRepository()
    budget_factory = BudgetFactory()
    quality_factory = QualityFactory()

    run_use_case = RunEvaluationUseCase(llm_provider, result_repo, quality_judge)
    curve_use_case = GenerateElasticityCurveUseCase(llm_provider, result_repo, quality_judge)
    optimize_use_case = OptimizeBudgetUseCase(llm_provider, result_repo, quality_judge)
    dashboard_use_case = DashboardUseCase(result_repo)

    _container_instance = AppContainer(
        llm_provider=llm_provider,
        result_repo=result_repo,
        quality_judge=quality_judge,
        task_repo=task_repo,
        model_repo=model_repo,
        budget_factory=budget_factory,
        quality_factory=quality_factory,
        run_evaluation_use_case=run_use_case,
        generate_curve_use_case=curve_use_case,
        optimize_use_case=optimize_use_case,
        dashboard_use_case=dashboard_use_case,
        _shared_http_client=judge_http_client,
    )
    return _container_instance


def get_container() -> AppContainer:
    if _container_instance is None:
        return build_container()
    return _container_instance


async def reset_container() -> None:
    """Test izolasyonu / graceful shutdown için container'ı sıfırlar."""
    global _container_instance
    if _container_instance is not None:
        await _container_instance.shutdown()
    _container_instance = None
