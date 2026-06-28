import pytest

from core.domain.entities import Task, Model, InferenceBudget, RunResult
from core.domain.value_objects import TokenCount, Cost, Duration, QualityScore, RetryCount
from core.domain.ports import LLMProviderPort, QualityJudgePort
from adapters.in_memory_repository import InMemoryRunResultRepository
from use_cases.run_evaluation import RunEvaluationUseCase
from use_cases.generate_elasticity_curve import GenerateElasticityCurveUseCase
from use_cases.dashboard import DashboardUseCase


class FakeLLMProvider(LLMProviderPort):
    """Deterministik, ağ çağrısı yapmayan sahte sağlayıcı."""

    async def run(self, task: Task, model: Model, budget_limit: InferenceBudget) -> RunResult:
        return RunResult(
            model=model,
            task=task,
            budget=InferenceBudget(
                input_tokens=budget_limit.input_tokens,
                output_tokens=TokenCount(50),
                duration=Duration(1.0),
                retries=RetryCount(0),
                tool_calls=0,
                agent_count=1,
                search_calls=0,
                gpu_seconds=0.0,
                api_cost=Cost(0.001),
            ),
            quality=QualityScore(0.0),
            output=f"fake-output-for-{task.id}",
            success=True,
        )

    async def list_available_models(self):
        return ["fake-model"]

    async def health_check(self) -> bool:
        return True


class FakeJudge(QualityJudgePort):
    async def score(self, task: Task, output: str):
        return 0.75, "fake rationale"


@pytest.fixture
def repo():
    return InMemoryRunResultRepository()


@pytest.fixture
def provider():
    return FakeLLMProvider()


@pytest.fixture
def judge():
    return FakeJudge()


@pytest.mark.asyncio
async def test_run_evaluation_saves_result(repo, provider, judge):
    use_case = RunEvaluationUseCase(provider, repo, judge)
    task = Task(id="t1", prompt="merhaba dünya")
    model = Model(name="fake-model")
    budget = InferenceBudget(
        input_tokens=TokenCount(10), output_tokens=TokenCount(20),
        duration=Duration(5.0), retries=RetryCount(0), tool_calls=0,
        agent_count=1, search_calls=0, gpu_seconds=0.0, api_cost=Cost(0.0),
    )

    result = await use_case.execute(task, model, budget)

    assert result.success is True
    assert result.quality.score == 0.75
    assert result.judge_rationale == "fake rationale"

    stored = await repo.get_by_task_model("t1", "fake-model")
    assert len(stored) == 1
    assert stored[0].id == result.id


@pytest.mark.asyncio
async def test_run_evaluation_without_judge_uses_neutral_quality(repo, provider):
    use_case = RunEvaluationUseCase(provider, repo, judge=None)
    task = Task(id="t2", prompt="test")
    model = Model(name="fake-model")
    budget = InferenceBudget(
        input_tokens=TokenCount(10), output_tokens=TokenCount(20),
        duration=Duration(5.0), retries=RetryCount(0), tool_calls=0,
        agent_count=1, search_calls=0, gpu_seconds=0.0, api_cost=Cost(0.0),
    )

    result = await use_case.execute(task, model, budget)
    assert result.quality.score == 0.5


@pytest.mark.asyncio
async def test_generate_elasticity_curve_produces_points(repo, provider, judge):
    use_case = GenerateElasticityCurveUseCase(provider, repo, judge)
    task = Task(id="t3", prompt="test")
    model = Model(name="fake-model")
    budgets = [
        InferenceBudget(
            input_tokens=TokenCount(n), output_tokens=TokenCount(n),
            duration=Duration(1.0), retries=RetryCount(0), tool_calls=0,
            agent_count=1, search_calls=0, gpu_seconds=0.0, api_cost=Cost(0.0),
        )
        for n in (100, 500, 2000)
    ]

    curve = await use_case.execute(task, model, budgets)
    assert len(curve.points) == 3


@pytest.mark.asyncio
async def test_dashboard_aggregates_kpis(repo, provider, judge):
    eval_use_case = RunEvaluationUseCase(provider, repo, judge)
    dashboard_use_case = DashboardUseCase(repo)

    task = Task(id="t4", prompt="test")
    model = Model(name="fake-model")
    budget = InferenceBudget(
        input_tokens=TokenCount(10), output_tokens=TokenCount(20),
        duration=Duration(5.0), retries=RetryCount(0), tool_calls=0,
        agent_count=1, search_calls=0, gpu_seconds=0.0, api_cost=Cost(0.01),
    )
    await eval_use_case.execute(task, model, budget)
    await eval_use_case.execute(task, model, budget)

    kpis = await dashboard_use_case.compare_models()
    assert len(kpis) == 1
    assert kpis[0]["model"] == "fake-model"
    assert kpis[0]["total_runs"] == 2
    assert kpis[0]["success_rate"] == 1.0
