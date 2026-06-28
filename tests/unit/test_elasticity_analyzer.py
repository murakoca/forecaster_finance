import pytest

from core.domain.entities import Model, Task, InferenceBudget, ComputeCurve
from core.domain.value_objects import TokenCount, Cost, Duration, QualityScore, RetryCount
from core.domain.services import ElasticityAnalyzer
from core.domain.exceptions import CurveDataInsufficientError


def make_budget(in_tok, out_tok, cost) -> InferenceBudget:
    return InferenceBudget(
        input_tokens=TokenCount(in_tok),
        output_tokens=TokenCount(out_tok),
        duration=Duration(10.0),
        retries=RetryCount(0),
        tool_calls=0,
        agent_count=1,
        search_calls=0,
        gpu_seconds=0.0,
        api_cost=Cost(cost),
    )


@pytest.fixture
def sample_curve() -> ComputeCurve:
    return ComputeCurve(
        model=Model(name="llama3.1"),
        task=Task(id="t1", prompt="p"),
        points=[
            (make_budget(100, 100, 0.01), QualityScore(0.3)),
            (make_budget(1000, 1000, 0.05), QualityScore(0.6)),
            (make_budget(5000, 5000, 0.20), QualityScore(0.9)),
        ],
    )


class TestElasticityAnalyzer:
    def test_empty_curve_raises(self):
        empty_curve = ComputeCurve(model=Model(name="m"), task=Task(id="t", prompt="p"))
        with pytest.raises(CurveDataInsufficientError):
            ElasticityAnalyzer.estimate_required_budget(empty_curve, QualityScore(0.5))

    def test_target_below_minimum_returns_first(self, sample_curve):
        result = ElasticityAnalyzer.estimate_required_budget(sample_curve, QualityScore(0.1))
        assert result.total_tokens() == 200  # ilk noktanın token toplamı

    def test_target_above_maximum_returns_last(self, sample_curve):
        result = ElasticityAnalyzer.estimate_required_budget(sample_curve, QualityScore(0.99))
        assert result.total_tokens() == 10000  # son noktanın token toplamı

    def test_interpolation_between_points(self, sample_curve):
        # 0.3 ile 0.6 arasında, hedef 0.45 -> tam ortada interpolasyon
        result = ElasticityAnalyzer.estimate_required_budget(sample_curve, QualityScore(0.45))
        # input_tokens: 100 + 0.5*(1000-100) = 550
        assert result.input_tokens.value == pytest.approx(550, abs=1)
