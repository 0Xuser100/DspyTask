from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from rag.retrieval import DocChunk
from tools.sqlite_tool import SQLResult


@dataclass
class Plan:
    needs_sql: bool
    rationale: str = ""
    date_range: Optional[Tuple[str, str]] = None
    category: Optional[str] = None
    metric: Optional[str] = None
    filters: Dict[str, Any] = field(default_factory=dict)
    doc_citations: List[str] = field(default_factory=list)


class AgentState(TypedDict, total=False):
    id: str
    question: str
    format_hint: str
    route: str
    retrieved: List[DocChunk]
    plan: Plan
    sql: str
    sql_result: SQLResult
    error: Optional[str]
    attempts: int
    citations: List[str]
    final_answer: Any
    explanation: str
    confidence: float
