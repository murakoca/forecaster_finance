import pytest
from httpx import AsyncClient, ASGITransport

import infrastructure.di_container as di
from adapters.in_memory_repository import InMemoryRunResultRepository
from tests.integration.test_use_cases import FakeLLMProvider, FakeJudge


@pytest.fixture
async def client(monkeypatch):
    """
    main.app'i gerçek Ollama/DB bağımlılığı olmadan test eder:
    DI container'ı sahte (fake) bileşenlerle yeniden kurarız.
    """
    from use_cases.run_evaluation import RunEvaluationUseCase
    from use_cases.generate_elasticity_curve import GenerateElasticityCurveUseCase
    from use_cases.optimize_budget import OptimizeBudgetUseCase
    from use_cases.dashboard import DashboardUseCase
    import httpx as httpx_module

    provider = FakeLLMProvider()
    judge = FakeJudge()
    repo = InMemoryRunResultRepository()

    fake_container = di.AppContainer(
        llm_provider=provider,
        result_repo=repo,
        quality_judge=judge,
        task_repo=di.TaskRepository(),
        model_repo=di.ModelRepository(),
        budget_factory=di.BudgetFactory(),
        quality_factory=di.QualityFactory(),
        run_evaluation_use_case=RunEvaluationUseCase(provider, repo, judge),
        generate_curve_use_case=GenerateElasticityCurveUseCase(provider, repo, judge),
        optimize_use_case=OptimizeBudgetUseCase(provider, repo, judge),
        dashboard_use_case=DashboardUseCase(repo),
        _shared_http_client=httpx_module.AsyncClient(),
    )

    monkeypatch.setattr(di, "_container_instance", fake_container)

    # main'i import etmeden önce DB/Ollama'ya gerçek bağlantı kurmasını engellemek için
    # lifespan'i atlayıp doğrudan app'i kullanıyoruz (init_db çağrısı SQLite memory'de hızlı çalışır).
    from main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_health_endpoint(client):
    resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ollama_reachable"] is True


@pytest.mark.asyncio
async def test_evaluate_endpoint(client):
    payload = {
        "task_id": "task-1",
        "prompt": "Bana kısa bir özet yaz.",
        "model_name": "fake-model",
        "input_tokens": 50,
        "output_tokens": 100,
    }
    resp = await client.post("/api/v1/evaluate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "fake-model"
    assert body["success"] is True
    assert body["quality"] == 0.75


@pytest.mark.asyncio
async def test_evaluate_validation_error_on_empty_prompt(client):
    payload = {
        "task_id": "task-1",
        "prompt": "",
        "model_name": "fake-model",
    }
    resp = await client.post("/api/v1/evaluate", json=payload)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_curves_endpoint(client):
    payload = {
        "task_id": "task-2",
        "prompt": "Detaylı bir analiz yap.",
        "model_name": "fake-model",
        "levels": 3,
    }
    resp = await client.post("/api/v1/curves", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["points"]) == 3


@pytest.mark.asyncio
async def test_dashboard_endpoint_empty_initially(client):
    resp = await client.get("/api/v1/dashboard")
    assert resp.status_code == 200
    assert resp.json() == {"models": []}


@pytest.mark.asyncio
async def test_models_endpoint(client):
    resp = await client.get("/api/v1/models")
    assert resp.status_code == 200
    assert "fake-model" in resp.json()["models"]
