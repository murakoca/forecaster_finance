"""
Bellek-içi (in-memory) repository.

Üretimde kullanılmaz; testlerde ve hızlı demo/CI ortamlarında DB bağımlılığı
olmadan use case'leri çalıştırmak için kullanılır.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from core.domain.ports import RunResultRepositoryPort
from core.domain.entities import RunResult


class InMemoryRunResultRepository(RunResultRepositoryPort):
    def __init__(self) -> None:
        self._store: Dict[str, List[RunResult]] = {}
        self._by_id: Dict[str, RunResult] = {}
        self._insertion_order: List[str] = []

    async def save(self, result: RunResult) -> None:
        key = self._make_key(result.task.id, result.model.name)
        self._store.setdefault(key, []).append(result)
        self._by_id[result.id] = result
        self._insertion_order.append(result.id)

    async def get_by_id(self, result_id: str) -> Optional[RunResult]:
        return self._by_id.get(result_id)

    async def get_by_task_model(self, task_id: str, model_name: str) -> List[RunResult]:
        return self._store.get(self._make_key(task_id, model_name), [])

    async def get_all_models(self) -> List[str]:
        return list({self._parse_key(k)[1] for k in self._store})

    async def get_all_tasks(self) -> List[str]:
        return list({self._parse_key(k)[0] for k in self._store})

    async def list_recent(self, limit: int = 50) -> List[RunResult]:
        ids = self._insertion_order[-limit:][::-1]
        return [self._by_id[i] for i in ids]

    @staticmethod
    def _make_key(task_id: str, model_name: str) -> str:
        return f"{task_id}::{model_name}"

    @staticmethod
    def _parse_key(key: str) -> tuple[str, str]:
        task_id, model_name = key.split("::", 1)
        return task_id, model_name
