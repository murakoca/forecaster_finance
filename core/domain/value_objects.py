"""
Value Objects - Domain'in temel, değişmez (immutable) yapı taşları.

Bu modül dış dünyaya (framework, DB, HTTP) hiçbir bağımlılık içermez.
Her value object kendi invariant'ını (geçerlilik kuralını) kendi içinde korur.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenCount:
    value: int

    def __post_init__(self) -> None:
        if self.value < 0:
            raise ValueError("Token sayısı negatif olamaz")

    def __add__(self, other: "TokenCount") -> "TokenCount":
        return TokenCount(self.value + other.value)


@dataclass(frozen=True, slots=True)
class Cost:
    amount: float
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.amount < 0.0:
            raise ValueError("Maliyet negatif olamaz")

    def __add__(self, other: "Cost") -> "Cost":
        if self.currency != other.currency:
            raise ValueError("Farklı para birimleri toplanamaz")
        return Cost(self.amount + other.amount, self.currency)


@dataclass(frozen=True, slots=True)
class Duration:
    seconds: float

    def __post_init__(self) -> None:
        if self.seconds < 0.0:
            raise ValueError("Süre negatif olamaz")

    def in_seconds(self) -> float:
        return self.seconds

    def in_ms(self) -> float:
        return self.seconds * 1000.0


@dataclass(frozen=True, slots=True)
class QualityScore:
    score: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.score <= 1.0):
            raise ValueError("QualityScore 0.0 ile 1.0 arasında olmalı")


@dataclass(frozen=True, slots=True)
class RetryCount:
    count: int

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("RetryCount negatif olamaz")
