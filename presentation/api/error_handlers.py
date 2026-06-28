"""
Domain exception'larını anlamlı HTTP yanıtlarına çeviren merkezi handler'lar.

Bu sayede route fonksiyonları try/except ile kirletilmez; FastAPI exception_handler
mekanizması tek bir yerden tüm hataları tutarlı bir JSON formatına çevirir.
"""
from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from core.domain.exceptions import (
    DomainError,
    InvalidBudgetError,
    ModelNotAvailableError,
    LLMProviderError,
    LLMTimeoutError,
    BudgetExceededError,
    CurveDataInsufficientError,
    RunResultNotFoundError,
)
from infrastructure.logging_setup import get_logger

logger = get_logger(__name__)

_STATUS_MAP: dict[type[DomainError], int] = {
    InvalidBudgetError: 422,
    ModelNotAvailableError: 404,
    RunResultNotFoundError: 404,
    CurveDataInsufficientError: 409,
    BudgetExceededError: 402,
    LLMTimeoutError: 504,
    LLMProviderError: 502,
}


def _status_for(exc: DomainError) -> int:
    for exc_type, status in _STATUS_MAP.items():
        if isinstance(exc, exc_type):
            return status
    return 500


async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
    status_code = _status_for(exc)
    if status_code >= 500:
        logger.error("Beklenmeyen domain hatası: %s", exc, exc_info=True)
    else:
        logger.info("Domain hatası (%s): %s", status_code, exc)
    return JSONResponse(
        status_code=status_code,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("İşlenmeyen hata: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "detail": "Beklenmeyen bir sunucu hatası oluştu."},
    )
