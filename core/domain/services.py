"""
Domain Servisleri - Birden fazla entity'yi koordine eden, durumsuz iş kuralları.
"""
from __future__ import annotations

from .entities import ComputeCurve, InferenceBudget, QualityScore
from .exceptions import CurveDataInsufficientError
from .value_objects import TokenCount, Cost, Duration, RetryCount


class ElasticityAnalyzer:
    """
    Bütçe (kaynak) ile kalite arasındaki ilişkiyi analiz eder.

    Üretimde daha sofistike bir model (örn. log-doğrusal regresyon,
    izotonik regresyon) ile değiştirilebilir; arayüz aynı kalır.
    """

    @staticmethod
    def estimate_required_budget(
        curve: ComputeCurve, target_quality: QualityScore
    ) -> InferenceBudget:
        sorted_points = sorted(curve.points, key=lambda p: p[0].total_tokens())
        if not sorted_points:
            raise CurveDataInsufficientError(
                "Eğride hiç veri noktası yok; önce /curves ile veri üretin."
            )

        if target_quality.score <= sorted_points[0][1].score:
            return sorted_points[0][0]

        for i in range(len(sorted_points) - 1):
            b1, q1 = sorted_points[i]
            b2, q2 = sorted_points[i + 1]
            if q1.score <= target_quality.score <= q2.score:
                denom = (q2.score - q1.score)
                ratio = (target_quality.score - q1.score) / denom if denom != 0 else 0.0
                return InferenceBudget(
                    input_tokens=TokenCount(
                        int(b1.input_tokens.value + ratio * (b2.input_tokens.value - b1.input_tokens.value))
                    ),
                    output_tokens=TokenCount(
                        int(b1.output_tokens.value + ratio * (b2.output_tokens.value - b1.output_tokens.value))
                    ),
                    duration=Duration(
                        b1.duration.seconds + ratio * (b2.duration.seconds - b1.duration.seconds)
                    ),
                    retries=RetryCount(
                        int(b1.retries.count + ratio * (b2.retries.count - b1.retries.count))
                    ),
                    tool_calls=int(b1.tool_calls + ratio * (b2.tool_calls - b1.tool_calls)),
                    agent_count=int(b1.agent_count + ratio * (b2.agent_count - b1.agent_count)),
                    search_calls=int(b1.search_calls + ratio * (b2.search_calls - b1.search_calls)),
                    gpu_seconds=b1.gpu_seconds + ratio * (b2.gpu_seconds - b1.gpu_seconds),
                    api_cost=Cost(b1.api_cost.amount + ratio * (b2.api_cost.amount - b1.api_cost.amount)),
                )

        # Hedef kalite, eğrideki en yüksek noktayı da aşıyor -> en üst bütçeyi öner
        return sorted_points[-1][0]
