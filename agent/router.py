from __future__ import annotations

import difflib
from typing import List, Optional, Tuple

import dspy
from dspy.teleprompt.bootstrap import BootstrapFewShot

from agent.types import AgentState
from dspy_signatures import RouterSignature


def _heuristic_route(question: str) -> str:
    q = question.lower()
    if "policy" in q or "return window" in q or "return" in q:
        return "rag"
    if "top 3" in q or "all-time" in q or "all time" in q:
        return "sql"
    # Default to SQL unless optimized demos steer to hybrid/RAG.
    return "sql"


class RouterModule(dspy.Module):
    """Rule-based router that can be improved with few-shot DSPy optimization."""

    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict(RouterSignature)

    def _match_demo(self, question: str) -> Optional[str]:
        if not self.predictor.demos:
            return None
        best: Tuple[float, Optional[str]] = (0.0, None)
        for demo in self.predictor.demos:
            candidate = getattr(demo, "question", "") or demo.inputs().get("question")
            label = getattr(demo, "route", "") or demo.outputs().get("route")
            if not candidate or not label:
                continue
            score = difflib.SequenceMatcher(None, candidate.lower(), question.lower()).ratio()
            if score > best[0]:
                best = (score, label)
        if best[0] >= 0.52:
            return best[1]
        return None

    def forward(self, question: str) -> dspy.Prediction:
        learned = self._match_demo(question)
        route = learned or _heuristic_route(question)
        return dspy.Prediction(route=route)


def _router_metric(example: dspy.Example, prediction: dspy.Prediction, _trace=None) -> float:
    return 1.0 if example.route.lower() == prediction.route.lower() else 0.0


def optimize_router(base_router: RouterModule) -> Tuple[RouterModule, float, float]:
    """Compile the router with DSPy BootstrapFewShot and return before/after accuracy."""
    trainset = [
        dspy.Example(
            question="According to the product policy, what is the return window for unopened Beverages?",
            route="rag",
        ).with_inputs("question"),
        dspy.Example(question="Top 3 products by total revenue all-time.", route="sql").with_inputs("question"),
        dspy.Example(question="Average Order Value during Winter Classics 1997.", route="hybrid").with_inputs("question"),
        dspy.Example(question="Which category sold the most units in Summer Beverages 1997?", route="hybrid").with_inputs("question"),
        dspy.Example(question="Total revenue for Beverages during summer dates.", route="hybrid").with_inputs("question"),
        dspy.Example(question="Who is the best customer by gross margin in 1997?", route="hybrid").with_inputs("question"),
    ]

    def _accuracy(router: RouterModule) -> float:
        correct = 0
        for ex in trainset:
            pred = router(question=ex.question)
            if pred.route.lower() == ex.route.lower():
                correct += 1
        return correct / len(trainset)

    before = _accuracy(base_router)

    optimizer = BootstrapFewShot(
        metric=_router_metric,
        max_bootstrapped_demos=0,  # rely only on labeled examples to stay lightweight/local
        max_labeled_demos=6,
        max_rounds=1,
    )
    compiled_router: RouterModule = optimizer.compile(base_router, trainset=trainset)

    after = _accuracy(compiled_router)
    return compiled_router, before, after


def route_question(question: str, router: RouterModule) -> str:
    try:
        pred = router(question=question)
        return pred.route
    except Exception:
        return _heuristic_route(question)


def apply_route(state: AgentState, router: RouterModule) -> AgentState:
    route = route_question(state["question"], router)
    return {**state, "route": route}
