"""
Domain Entities - İş kurallarının yaşadığı yer.

Hiçbir entity; FastAPI, SQLAlchemy, httpx veya Ollama'yı bilmez.
Bu katman test edilebilirliğin ve uzun ömürlülüğün garantisidir.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Tuple
import uuid

from .value_objects import TokenCount, Cost, Duration, QualityScore, RetryCount


@dataclass(frozen=True, slots=True)
class Model:
    name: str
    provider: str = "ollama"

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Model adı boş olamaz")


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    prompt: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValueError("Task prompt boş olamaz")


@dataclass(slots=True)
class InferenceBudget:
    """
    Bir çalıştırmaya tahsis edilen veya gerçekleşen kaynak bütçesi.
    `_limit` olarak kullanıldığında: üst sınırları temsil eder.
    `_actual` olarak kullanıldığında: gerçekleşen tüketimi temsil eder.
    """
    input_tokens: TokenCount
    output_tokens: TokenCount
    duration: Duration
    retries: RetryCount
    tool_calls: int
    agent_count: int
    search_calls: int
    gpu_seconds: float
    api_cost: Cost

    def __post_init__(self) -> None:
        if self.tool_calls < 0:
            raise ValueError("tool_calls negatif olamaz")
        if self.agent_count < 0:
            raise ValueError("agent_count negatif olamaz")
        if self.search_calls < 0:
            raise ValueError("search_calls negatif olamaz")
        if self.gpu_seconds < 0:
            raise ValueError("gpu_seconds negatif olamaz")

    def total_tokens(self) -> int:
        return self.input_tokens.value + self.output_tokens.value

    def total_cost(self) -> float:
        return self.api_cost.amount

    def total_duration_seconds(self) -> float:
        return self.duration.in_seconds()


@dataclass(slots=True)
class RunResult:
    model: Model
    task: Task
    budget: InferenceBudget
    quality: QualityScore
    output: str
    success: bool
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    error_message: str | None = None
    judge_rationale: str | None = None

    def quality_per_dollar(self) -> float:
        cost = self.budget.total_cost()
        return self.quality.score / cost if cost > 0 else float("inf")

    def quality_per_second(self) -> float:
        dur = self.budget.total_duration_seconds()
        return self.quality.score / dur if dur > 0 else float("inf")

    def quality_per_token(self) -> float:
        tokens = self.budget.total_tokens()
        return self.quality.score / tokens if tokens > 0 else float("inf")


@dataclass(slots=True)
class ComputeCurve:
    model: Model
    task: Task
    points: List[Tuple[InferenceBudget, QualityScore]] = field(default_factory=list)

    def elasticity_coefficient(self) -> float:
        """Token sayısı arttıkça kalitenin ne kadar değiştiğini gösteren basit eğim."""
        if len(self.points) < 2:
            return 0.0
        sorted_points = sorted(self.points, key=lambda p: p[0].total_tokens())
        first = sorted_points[0]
        last = sorted_points[-1]
        delta_q = last[1].score - first[1].score
        delta_tokens = last[0].total_tokens() - first[0].total_tokens()
        return delta_q / delta_tokens if delta_tokens > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "model": self.model.name,
            "task": self.task.id,
            "elasticity": self.elasticity_coefficient(),
            "points": [
                {
                    "input_tokens": p[0].input_tokens.value,
                    "output_tokens": p[0].output_tokens.value,
                    "cost": p[0].total_cost(),
                    "duration": p[0].total_duration_seconds(),
                    "quality": p[1].score,
                }
                for p in self.points
            ],
        }
