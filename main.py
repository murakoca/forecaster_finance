from fastapi import FastAPI
from presentation.api.routes import router
from infrastructure.config import settings
from infrastructure.di_container import get_container, AppContainer
from core.domain.entities import Task, Model
from core.domain.value_objects import TokenCount, Duration, RetryCount, Cost
import asyncio

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    debug=settings.debug,
)

app.include_router(router, prefix="/api/v1")


async def seed_sample_evaluations(container: AppContainer):
    """
    API başlarken birkaç örnek değerlendirme yapıp veri tabanına kaydeder.
    """
    tasks = [
        Task(id="task1", prompt="Explain quantum computing in simple terms.", description=""),
        Task(id="task2", prompt="Write a short poem about AI.", description=""),
    ]
    models = [
        Model(name="llama3", provider="mock"),
        Model(name="gpt-4", provider="mock"),
    ]
    # Farklı bütçe seviyeleri (hızlı, orta, yüksek)
    budgets = [
        {
            "input_tokens": TokenCount(100),
            "output_tokens": TokenCount(200),
            "duration": Duration(5.0),
            "retries": RetryCount(0),
            "tool_calls": 0,
            "agent_count": 1,
            "search_calls": 0,
            "gpu_seconds": 0.0,
            "api_cost": Cost(0.01),
        },
        {
            "input_tokens": TokenCount(500),
            "output_tokens": TokenCount(1000),
            "duration": Duration(15.0),
            "retries": RetryCount(1),
            "tool_calls": 2,
            "agent_count": 1,
            "search_calls": 1,
            "gpu_seconds": 0.0,
            "api_cost": Cost(0.05),
        },
        {
            "input_tokens": TokenCount(2000),
            "output_tokens": TokenCount(4000),
            "duration": Duration(60.0),
            "retries": RetryCount(3),
            "tool_calls": 5,
            "agent_count": 2,
            "search_calls": 3,
            "gpu_seconds": 0.0,
            "api_cost": Cost(0.20),
        },
    ]

    use_case = container.run_evaluation_use_case
    for task in tasks:
        for model in models:
            for b in budgets:
                # Bütçe objesini yeniden oluştur (value object'ler immutable olduğu için)
                from core.domain.entities import InferenceBudget
                budget = InferenceBudget(
                    input_tokens=b["input_tokens"],
                    output_tokens=b["output_tokens"],
                    duration=b["duration"],
                    retries=b["retries"],
                    tool_calls=b["tool_calls"],
                    agent_count=b["agent_count"],
                    search_calls=b["search_calls"],
                    gpu_seconds=b["gpu_seconds"],
                    api_cost=b["api_cost"],
                )
                # Her çalıştırma öncesi biraz bekle (mock provider hemen döner zaten)
                await use_case.execute(task, model, budget)
                await asyncio.sleep(0.1)  # Kısa aralık


@app.on_event("startup")
async def startup_event():
    container = get_container()
    # Eğer veritabanında hiç sonuç yoksa seed'le
    # (opsiyonel: her seferinde değil, sadece boşsa çalışması için kontrol)
    existing_models = await container.result_repo.get_all_models()
    if not existing_models:
        print("ℹ️  Veri bulunamadı, örnek değerlendirmeler yapılıyor...")
        await seed_sample_evaluations(container)
        print("✅ Örnek veriler yüklendi.")
    else:
        print(f"ℹ️  Zaten {len(existing_models)} model için veri var, seed atlanıyor.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)