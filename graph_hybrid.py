from __future__ import annotations

from pathlib import Path
from typing import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.planner import build_plan
from agent.router import RouterModule, apply_route
from agent.state import log_event
from agent.synthesizer import synthesize
from agent.types import AgentState, Plan
from agent.sql_builder import build_sql
from rag.retrieval import LocalRetriever
from tools.sqlite_tool import SQLResult, SQLiteTool


def retrieve_node(retriever: LocalRetriever, log_path: Path) -> Callable[[AgentState], AgentState]:
    def _retrieve(state: AgentState) -> AgentState:
        results = retriever.search(state["question"], k=4)
        log_event({"node": "retrieve", "id": state["id"], "hits": [r.chunk_id for r in results]}, log_path)
        return {**state, "retrieved": results}

    return _retrieve


def plan_node(log_path: Path) -> Callable[[AgentState], AgentState]:
    def _plan(state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])  # type: ignore
        plan = build_plan(state["question"], state.get("format_hint", ""), retrieved)
        log_event({"node": "plan", "id": state["id"], "plan": plan.metric, "dates": plan.date_range}, log_path)
        return {**state, "plan": plan}

    return _plan


def sql_node(log_path: Path) -> Callable[[AgentState], AgentState]:
    def _sql(state: AgentState) -> AgentState:
        plan: Plan = state.get("plan")  # type: ignore
        if not plan or not plan.needs_sql:
            return {**state, "sql": "", "error": None}
        sql = build_sql(plan)
        log_event({"node": "sql_gen", "id": state["id"], "metric": plan.metric}, log_path)
        return {**state, "sql": sql, "error": None}

    return _sql


def execute_node(db: SQLiteTool, log_path: Path) -> Callable[[AgentState], AgentState]:
    def _execute(state: AgentState) -> AgentState:
        sql = state.get("sql", "")
        if not sql:
            return {**state, "sql_result": SQLResult(columns=[], rows=[]), "error": None}
        result = db.run(sql)
        log_event({"node": "execute", "id": state["id"], "error": result.error}, log_path)
        return {**state, "sql_result": result, "error": result.error}

    return _execute


def repair_node(log_path: Path) -> Callable[[AgentState], AgentState]:
    def _repair(state: AgentState) -> AgentState:
        attempts = state.get("attempts", 0) + 1
        sql = state.get("sql", "")
        tweaked_sql = sql.replace('"', "") if '"' in sql else sql
        log_event({"node": "repair", "id": state["id"], "attempts": attempts}, log_path)
        return {**state, "attempts": attempts, "sql": tweaked_sql, "error": None}

    return _repair


def synth_node(log_path: Path) -> Callable[[AgentState], AgentState]:
    def _synth(state: AgentState) -> AgentState:
        next_state = synthesize(state)
        log_event({"node": "synth", "id": state["id"]}, log_path)
        return next_state

    return _synth


def needs_retrieval(state: AgentState) -> str:
    route = state.get("route", "hybrid")
    return "retrieve" if route in {"rag", "hybrid"} else "plan"


def requires_sql(state: AgentState) -> str:
    plan: Plan = state.get("plan")  # type: ignore
    if plan and not plan.needs_sql:
        return "synth"
    return "sql"


def has_error(state: AgentState) -> str:
    if state.get("error") and state.get("attempts", 0) < 2:
        return "repair"
    return "synth"


def build_graph(
    router: RouterModule,
    retriever: LocalRetriever,
    db: SQLiteTool,
    log_path: Path = Path("logs/trace.jsonl"),
):
    graph = StateGraph(AgentState)

    def _route(state: AgentState) -> AgentState:
        updated = apply_route(state, router)
        log_event({"node": "route", "id": state["id"], "route": updated.get("route")}, log_path)
        return updated

    graph.add_node("route", _route)
    graph.add_node("retrieve", retrieve_node(retriever, log_path))
    graph.add_node("plan", plan_node(log_path))
    graph.add_node("sql", sql_node(log_path))
    graph.add_node("execute", execute_node(db, log_path))
    graph.add_node("repair", repair_node(log_path))
    graph.add_node("synth", synth_node(log_path))

    graph.set_entry_point("route")
    graph.add_conditional_edges("route", needs_retrieval, {"retrieve": "retrieve", "plan": "plan"})
    graph.add_edge("retrieve", "plan")
    graph.add_conditional_edges("plan", requires_sql, {"synth": "synth", "sql": "sql"})
    graph.add_edge("sql", "execute")
    graph.add_conditional_edges("execute", has_error, {"repair": "repair", "synth": "synth"})
    graph.add_edge("repair", "sql")
    graph.add_edge("synth", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)
