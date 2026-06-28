"""
Tüm modeller için karşılaştırmalı KPI dashboard'u üreten use case.
"""
from __future__ import annotations

from typing import List, Dict, Any

from core.domain.ports import RunResultRepositoryPort
from core.domain.entities import RunResult


class DashboardUseCase:
    def __init__(self, repo: RunResultRepositoryPort) -> None:
        self.repo = repo

    async def get_model_kpis(self, model_name: str) -> Dict[str, Any]:
        tasks = await self.repo.get_all_tasks()
        all_results: List[RunResult] = []
        for task_id in tasks:
            results = await self.repo.get_by_task_model(task_id, model_name)
            all_results.extend(results)

        if not all_results:
            return {}

        successful = [r for r in all_results if r.success]
        total_cost = sum(r.budget.total_cost() for r in all_results)
        total_duration = sum(r.budget.total_duration_seconds() for r in all_results)
        total_quality = sum(r.quality.score for r in successful)
        count = len(all_results)
        success_count = len(successful)

        return {
            "model": model_name,
            "total_runs": count,
            "successful_runs": success_count,
            "success_rate": success_count / count if count else 0.0,
            "avg_quality": total_quality / success_count if success_count else 0.0,
            "total_cost": total_cost,
            "total_duration": total_duration,
            "quality_per_dollar": total_quality / total_cost if total_cost > 0 else float("inf"),
            "quality_per_second": total_quality / total_duration if total_duration > 0 else float("inf"),
        }

    async def compare_models(self) -> List[Dict[str, Any]]:
        models = await self.repo.get_all_models()
        kpis = []
        for model in models:
            kpi = await self.get_model_kpis(model)
            if kpi:
                kpis.append(kpi)
        return kpis
