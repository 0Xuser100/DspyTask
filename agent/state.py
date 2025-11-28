from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from agent.types import AgentState


def make_state(question_id: str, question: str, format_hint: str) -> AgentState:
    return {
        "id": question_id,
        "question": question,
        "format_hint": format_hint,
        "attempts": 0,
        "citations": [],
    }


def log_event(event: Dict[str, Any], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
