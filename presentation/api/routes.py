from fastapi import APIRouter, Depends
from presentation.api.schemas import (
    EvaluationRequest, EvaluationResponse,
    CurveRequest, CurveResponse, CurvePoint,
    OptimizeRequest, OptimizeResponse, BudgetSuggestion,
    DashboardResponse
)
from infrastructure.di_container import get_container

router = APIRouter()


def container():
    return get_container()


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(request: EvaluationRequest):
    c = container()
    task = c.task_repo.get_or_create(request.task_id, request.prompt)
    model = c.model_repo.get_or_create(request.model_name, request.provider)
    budget = c.budget_factory.create_from_request(request)
    result = await c.run_evaluation_use_case.execute(task, model, budget)
    return EvaluationResponse(
        model=result.model.name,
        task_id=result.task.id,
        quality=result.quality.score,
        cost=result.budget.total_cost(),
        duration=result.budget.total_duration_seconds(),
        total_tokens=result.budget.total_tokens(),
        retries=result.budget.retries.count,
        tool_calls=result.budget.tool_calls,
        output=result.output,
        success=result.success,
        quality_per_dollar=result.quality_per_dollar(),
        quality_per_second=result.quality_per_second(),
        quality_per_token=result.quality_per_token(),
    )


@router.post("/curves", response_model=CurveResponse)
async def generate_curve(request: CurveRequest):
    c = container()
    task = c.task_repo.get_or_create(request.task_id, request.prompt)
    model = c.model_repo.get_or_create(request.model_name, request.provider)
    budgets = c.budget_factory.create_levels(request.levels)
    curve = await c.generate_curve_use_case.execute(task, model, budgets)
    return CurveResponse(
        model=curve.model.name,
        task_id=curve.task.id,
        elasticity=curve.elasticity_coefficient(),
        points=[
            CurvePoint(
                input_tokens=p[0].input_tokens.value,
                output_tokens=p[0].output_tokens.value,
                cost=p[0].total_cost(),
                duration=p[0].total_duration_seconds(),
                quality=p[1].score,
            ) for p in curve.points
        ]
    )


@router.post("/optimize", response_model=OptimizeResponse)
async def optimize(request: OptimizeRequest):
    c = container()
    task = c.task_repo.get_or_create(request.task_id, request.prompt)
    model = c.model_repo.get_or_create(request.model_name, request.provider)
    target_quality = c.quality_factory.create(request.target_quality)
    suggested = await c.optimize_use_case.suggest(task, model, target_quality)
    return OptimizeResponse(
        model=model.name,
        suggested_budget=BudgetSuggestion(
            input_tokens=suggested.input_tokens.value,
            output_tokens=suggested.output_tokens.value,
            duration_seconds=suggested.duration.seconds,
            max_retries=suggested.retries.count,
            max_tool_calls=suggested.tool_calls,
            max_agent_count=suggested.agent_count,
            max_search_calls=suggested.search_calls,
            max_api_cost=suggested.api_cost.amount,
            expected_quality=target_quality.score,
        )
    )


@router.get("/dashboard", response_model=DashboardResponse)
async def dashboard():
    c = container()
    kpis = await c.dashboard_use_case.compare_models()
    return DashboardResponse(models=kpis)