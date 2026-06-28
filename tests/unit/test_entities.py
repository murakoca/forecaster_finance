import pytest

from core.domain.entities import Model, Task, InferenceBudget, RunResult, ComputeCurve
from core.domain.value_objects import TokenCount, Cost, Duration, QualityScore, RetryCount


def make_budget(in_tok=100, out_tok=200, cost=0.01, dur=5.0) -> InferenceBudget:
    return InferenceBudget(
        input_tokens=TokenCount(in_tok),
        output_tokens=TokenCount(out_tok),
        duration=Duration(dur),
        retries=RetryCount(0),
        tool_calls=0,
        agent_count=1,
        search_calls=0,
        gpu_seconds=0.0,
        api_cost=Cost(cost),
    )


class TestModel:
    def test_empty_name_raises(self):
        with pytest.raises(ValueError):
            Model(name="")


class TestTask:
    def test_empty_prompt_raises(self):
        with pytest.raises(ValueError):
            Task(id="t1", prompt="")


class TestInferenceBudget:
    def test_total_tokens(self):
        budget = make_budget(in_tok=100, out_tok=200)
        assert budget.total_tokens() == 300

    def test_negative_tool_calls_raises(self):
        with pytest.raises(ValueError):
            InferenceBudget(
                input_tokens=TokenCount(1),
                output_tokens=TokenCount(1),
                duration=Duration(1.0),
                retries=RetryCount(0),
                tool_calls=-1,
                agent_count=1,
                search_calls=0,
                gpu_seconds=0.0,
                api_cost=Cost(0.0),
            )


class TestRunResult:
    def test_quality_per_dollar_infinite_when_free(self):
        budget = make_budget(cost=0.0)
        result = RunResult(
            model=Model(name="llama3.1"),
            task=Task(id="t1", prompt="hello"),
            budget=budget,
            quality=QualityScore(0.8),
            output="hi",
            success=True,
        )
        assert result.quality_per_dollar() == float("inf")

    def test_quality_per_dollar_normal(self):
        budget = make_budget(cost=0.1)
        result = RunResult(
            model=Model(name="llama3.1"),
            task=Task(id="t1", prompt="hello"),
            budget=budget,
            quality=QualityScore(0.8),
            output="hi",
            success=True,
        )
        assert result.quality_per_dollar() == pytest.approx(8.0)


class TestComputeCurve:
    def test_elasticity_with_no_points(self):
        curve = ComputeCurve(model=Model(name="m"), task=Task(id="t", prompt="p"))
        assert curve.elasticity_coefficient() == 0.0

    def test_elasticity_increasing_quality(self):
        curve = ComputeCurve(
            model=Model(name="m"),
            task=Task(id="t", prompt="p"),
            points=[
                (make_budget(in_tok=100, out_tok=0), QualityScore(0.2)),
                (make_budget(in_tok=1000, out_tok=0), QualityScore(0.8)),
            ],
        )
        # delta_q=0.6, delta_tokens=900 -> ~0.000667
        assert curve.elasticity_coefficient() == pytest.approx(0.6 / 900)
