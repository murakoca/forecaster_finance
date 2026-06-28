import pytest

from core.domain.value_objects import TokenCount, Cost, Duration, QualityScore, RetryCount


class TestTokenCount:
    def test_valid_value(self):
        assert TokenCount(100).value == 100

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            TokenCount(-1)

    def test_addition(self):
        assert (TokenCount(10) + TokenCount(20)).value == 30


class TestCost:
    def test_negative_raises(self):
        with pytest.raises(ValueError):
            Cost(-0.01)

    def test_addition_same_currency(self):
        assert (Cost(1.0) + Cost(2.0)).amount == 3.0

    def test_addition_different_currency_raises(self):
        with pytest.raises(ValueError):
            Cost(1.0, "USD") + Cost(1.0, "EUR")


class TestDuration:
    def test_negative_raises(self):
        with pytest.raises(ValueError):
            Duration(-1.0)

    def test_in_ms(self):
        assert Duration(1.5).in_ms() == 1500.0


class TestQualityScore:
    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
    def test_valid_range(self, score):
        assert QualityScore(score).score == score

    @pytest.mark.parametrize("score", [-0.01, 1.01])
    def test_out_of_range_raises(self, score):
        with pytest.raises(ValueError):
            QualityScore(score)


class TestRetryCount:
    def test_negative_raises(self):
        with pytest.raises(ValueError):
            RetryCount(-1)
