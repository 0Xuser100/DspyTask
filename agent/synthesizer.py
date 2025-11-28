from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.types import AgentState, Plan
from rag.retrieval import DocChunk
from tools.sqlite_tool import SQLResult, extract_tables_from_sql


def _format_float(val: float, places: int = 2) -> float:
    return round(float(val), places)


def _coerce_answer(raw: Any, format_hint: str) -> Any:
    fmt = format_hint.strip().lower()
    if fmt.startswith("int"):
        return int(raw)
    if fmt.startswith("float"):
        return float(raw)
    if fmt.startswith("{") and isinstance(raw, dict):
        return raw
    if fmt.startswith("list") and isinstance(raw, list):
        return raw
    return raw


def _extract_policy(retrieved: List[DocChunk]) -> Tuple[Optional[int], List[str]]:
    for chunk in retrieved:
        if "beverages" in chunk.content.lower():
            for token in chunk.content.split():
                if token.isdigit():
                    return int(token), [chunk.chunk_id]
    policy_path = Path("docs/product_policy.md")
    if policy_path.exists():
        text = policy_path.read_text(encoding="utf-8")
        for token in text.split():
            if token.isdigit():
                return int(token), ["product_policy::chunk0"]
    return None, []


def synthesize(state: AgentState) -> AgentState:
    plan: Plan = state.get("plan")  # type: ignore
    retrieved: List[DocChunk] = state.get("retrieved", [])  # type: ignore
    sql_result: SQLResult = state.get("sql_result", SQLResult(columns=[], rows=[], error=None))  # type: ignore

    citations = set(state.get("citations", []))
    if plan and plan.doc_citations:
        citations.update(plan.doc_citations)

    final_answer: Any = None
    explanation = ""

    if plan and plan.metric == "policy":
        value, doc_cites = _extract_policy(retrieved)
        citations.update(doc_cites)
        final_answer = value
        explanation = "Pulled Beverages return window from product policy doc."

    elif plan and plan.metric == "top_category_qty":
        if sql_result.rows:
            row = sql_result.rows[0]
            category = row[0]
            qty = int(row[1])
            final_answer = {"category": category, "quantity": qty}
            explanation = "Summed quantities by category within campaign dates."

    elif plan and plan.metric == "aov":
        if sql_result.rows:
            final_answer = _format_float(sql_result.rows[0][0] or 0.0, 2)
            explanation = "Calculated AOV using KPI definition over Winter dates."

    elif plan and plan.metric == "top_products_revenue":
        rows = sql_result.rows or []
        final_answer = [
            {"product": r[0], "revenue": _format_float(r[1], 2)} for r in rows[:3]
        ]
        explanation = "Ranked products by revenue across all history."

    elif plan and plan.metric == "category_revenue":
        if sql_result.rows:
            final_answer = _format_float(sql_result.rows[0][0] or 0.0, 2)
            explanation = f"Computed revenue for {plan.category or 'category'} within campaign dates."

    elif plan and plan.metric == "gross_margin":
        if sql_result.rows:
            row = sql_result.rows[0]
            final_answer = {"customer": row[0], "margin": _format_float(row[1], 2)}
            explanation = "Approximated gross margin with cost=70% of UnitPrice."

    else:
        # Fallback mirrors top-products output.
        rows = sql_result.rows or []
        final_answer = [{"product": r[0], "revenue": _format_float(r[1], 2)} for r in rows]
        explanation = "Defaulted to revenue ranking."

    # Table citations
    if state.get("sql"):
        for table in extract_tables_from_sql(state["sql"]):
            citations.add(table)

    # Add doc citations from retrieved if we used them
    if plan and plan.metric in {"aov", "gross_margin"}:
        for chunk in retrieved:
            if plan.metric == "aov" and "aov" in chunk.content.lower():
                citations.add(chunk.chunk_id)
            if plan.metric == "gross_margin" and "gross margin" in chunk.content.lower():
                citations.add(chunk.chunk_id)

    confidence = 0.65
    if sql_result.rows:
        confidence += 0.15
    if plan and plan.needs_sql and sql_result.error:
        confidence -= 0.25
    if state.get("attempts", 0) > 0:
        confidence -= 0.05 * state["attempts"]
    if plan and not plan.needs_sql and final_answer is not None:
        confidence = 0.9

    format_hint = state.get("format_hint", "")
    if final_answer is not None:
        final_answer = _coerce_answer(final_answer, format_hint)

    return {
        **state,
        "final_answer": final_answer,
        "explanation": explanation if explanation else (plan.rationale if plan else ""),
        "citations": sorted(citations),
        "confidence": max(0.0, min(1.0, confidence)),
    }
