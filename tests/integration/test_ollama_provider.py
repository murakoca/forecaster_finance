import httpx
import pytest
import respx

from adapters.ollama_provider import OllamaLLMProvider, OllamaQualityJudge, HeuristicQualityJudge
from core.domain.entities import Task, Model, InferenceBudget
from core.domain.value_objects import TokenCount, Duration, RetryCount, Cost
from core.domain.exceptions import ModelNotAvailableError


def make_budget(retries=0) -> InferenceBudget:
    return InferenceBudget(
        input_tokens=TokenCount(50), output_tokens=TokenCount(100),
        duration=Duration(30.0), retries=RetryCount(retries), tool_calls=0,
        agent_count=1, search_calls=0, gpu_seconds=0.0, api_cost=Cost(0.0),
    )


@pytest.mark.asyncio
@respx.mock
async def test_run_success_parses_real_token_counts():
    respx.post("http://fake-ollama:11434/api/generate").mock(
        return_value=httpx.Response(
            200,
            json={
                "response": "Merhaba, ben bir LLM yanıtıyım.",
                "prompt_eval_count": 12,
                "eval_count": 34,
            },
        )
    )

    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    task = Task(id="t1", prompt="selam ver")
    model = Model(name="llama3.1")

    result = await provider.run(task, model, make_budget())

    assert result.success is True
    assert result.budget.input_tokens.value == 12
    assert result.budget.output_tokens.value == 34
    assert result.output == "Merhaba, ben bir LLM yanıtıyım."

    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_run_404_raises_model_not_available():
    respx.post("http://fake-ollama:11434/api/generate").mock(
        return_value=httpx.Response(404, json={"error": "model not found"})
    )

    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    task = Task(id="t1", prompt="selam")
    model = Model(name="bilinmeyen-model")

    with pytest.raises(ModelNotAvailableError):
        await provider.run(task, model, make_budget())

    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_run_retries_on_failure_then_succeeds():
    route = respx.post("http://fake-ollama:11434/api/generate")
    route.side_effect = [
        httpx.Response(500, json={"error": "internal"}),
        httpx.Response(200, json={"response": "ok", "prompt_eval_count": 5, "eval_count": 5}),
    ]

    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    task = Task(id="t1", prompt="selam")
    model = Model(name="llama3.1")

    result = await provider.run(task, model, make_budget(retries=2))

    assert result.success is True
    assert result.output == "ok"

    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_list_available_models():
    respx.get("http://fake-ollama:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "llama3.1"}, {"name": "mistral"}]})
    )

    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    models = await provider.list_available_models()

    assert models == ["llama3.1", "mistral"]
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_health_check_true_on_200():
    respx.get("http://fake-ollama:11434/api/tags").mock(return_value=httpx.Response(200, json={}))
    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    assert await provider.health_check() is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_health_check_false_on_connection_error():
    respx.get("http://fake-ollama:11434/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    provider = OllamaLLMProvider(base_url="http://fake-ollama:11434")
    assert await provider.health_check() is False
    await provider.aclose()


class TestOllamaQualityJudge:
    @pytest.mark.asyncio
    @respx.mock
    async def test_parses_score_and_rationale(self):
        respx.post("http://fake-ollama:11434/api/generate").mock(
            return_value=httpx.Response(
                200,
                json={"response": "SKOR: 0.85\nGEREKÇE: Çıktı talimata uygun ve eksiksiz."},
            )
        )
        client = httpx.AsyncClient(base_url="http://fake-ollama:11434")
        judge = OllamaQualityJudge(client, judge_model="llama3.1")
        task = Task(id="t1", prompt="bir şiir yaz")

        score, rationale = await judge.score(task, "Bahar geldi, çiçekler açtı.")

        assert score == pytest.approx(0.85)
        assert "uygun" in rationale
        await client.aclose()

    @pytest.mark.asyncio
    async def test_empty_output_scores_zero(self):
        client = httpx.AsyncClient(base_url="http://fake-ollama:11434")
        judge = OllamaQualityJudge(client)
        task = Task(id="t1", prompt="p")

        score, rationale = await judge.score(task, "   ")

        assert score == 0.0
        await client.aclose()


class TestHeuristicQualityJudge:
    @pytest.mark.asyncio
    async def test_longer_output_scores_higher(self):
        judge = HeuristicQualityJudge()
        task = Task(id="t1", prompt="p")

        short_score, _ = await judge.score(task, "kısa")
        long_score, _ = await judge.score(task, "x" * 600)

        assert long_score > short_score
