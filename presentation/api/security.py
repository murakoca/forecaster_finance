"""
Basit güvenlik katmanları:
- API Key doğrulama (settings.api_key ayarlandıysa zorunlu).
- Bellek-içi sliding-window rate limiter (tek-instance dağıtımlar için yeterli;
  çok-instance dağıtımlarda Redis tabanlı bir limiter ile değiştirilmelidir).

Not: Bu basit limiter, endüstriyel ölçek büyüdüğünde (birden fazla pod/instance)
Redis (örn. `slowapi` + Redis backend) ile değiştirilmeye hazır şekilde, ayrı
bir modülde tutulur.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request, status

from infrastructure.config import settings


async def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key is None:
        return  # API key zorunlu değil
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Geçersiz veya eksik X-API-Key header'ı.",
        )


class InMemoryRateLimiter:
    def __init__(self, max_requests_per_minute: int) -> None:
        self._max = max_requests_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> bool:
        now = time.monotonic()
        window_start = now - 60.0
        hits = self._hits[client_key]
        while hits and hits[0] < window_start:
            hits.popleft()
        if len(hits) >= self._max:
            return False
        hits.append(now)
        return True


_rate_limiter = InMemoryRateLimiter(settings.rate_limit_per_minute)


async def enforce_rate_limit(request: Request) -> None:
    client_key = request.client.host if request.client else "unknown"
    if not _rate_limiter.check(client_key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit aşıldı: dakikada en fazla {settings.rate_limit_per_minute} istek.",
        )
