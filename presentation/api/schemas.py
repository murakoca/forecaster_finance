from pydantic import BaseModel, Field
from typing import List, Optional


class EvaluationRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    task_id: str
    prompt: str
    model_name: str
    provider: str = "mock"
    input_tokens: int = Field(100, description="maksimum giriş token")
    output_tokens: int = Field(200, description="maksimum çıkış token")
    duration_seconds: float = 5.0
    max_retries: int = 0
    max_tool_calls: int = 0
    max_agent_count: int = 1
    max_search_calls: int = 0
    max_api_cost: float = 0.01


class EvaluationResponse(BaseModel):
    model: str
    task_id: str
    quality: float
    cost: float
    duration: float
    total_tokens: int
    retries: int
    tool_calls: int
    output: str
    success: bool
    quality_per_dollar: float
    quality_per_second: float
    quality_per_token: float


class CurveRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    task_id: str
    prompt: str
    model_name: str
    provider: str = "mock"
    levels: int = Field(3, ge=2, description="Kaç farklı bütçe seviyesi")


class CurvePoint(BaseModel):
    input_tokens: int
    output_tokens: int
    cost: float
    duration: float
    quality: float


class CurveResponse(BaseModel):
    model: str
    task_id: str
    elasticity: float
    points: list[CurvePoint]


class OptimizeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    task_id: str
    prompt: str
    model_name: str
    target_quality: float = Field(0.8, ge=0.0, le=1.0)


class BudgetSuggestion(BaseModel):
    input_tokens: int
    output_tokens: int
    duration_seconds: float
    max_retries: int
    max_tool_calls: int
    max_agent_count: int
    max_search_calls: int
    max_api_cost: float
    expected_quality: float


class OptimizeResponse(BaseModel):
    model: str
    suggested_budget: BudgetSuggestion


class DashboardKPIs(BaseModel):
    model: str
    total_runs: int
    avg_quality: float
    total_cost: float
    total_duration: float
    quality_per_dollar: float
    quality_per_second: float


class DashboardResponse(BaseModel):
    models: list[DashboardKPIs]