from __future__ import annotations

import json
from pathlib import Path
from typing import List

import click
import dspy

from agent.router import RouterModule, optimize_router
from agent.state import make_state
from graph_hybrid import build_graph
from rag.retrieval import LocalRetriever
from tools.sqlite_tool import SQLiteTool


@click.command()
@click.option("--batch", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--out", required=True, type=click.Path(dir_okay=False))
@click.option("--optimize-router/--no-optimize-router", "optimize_router_flag", default=True, show_default=True)
def main(batch: str, out: str, optimize_router_flag: bool):
    batch_path = Path(batch)
    out_path = Path(out)

    retriever = LocalRetriever(Path("docs"))
    db = SQLiteTool(Path("data/northwind.sqlite"))
    router = RouterModule()
    router_metrics = None

    if optimize_router_flag:
        router, before, after = optimize_router(router)
        router_metrics = {"before": before, "after": after}

    app = build_graph(router=router, retriever=retriever, db=db)

    outputs: List[dict] = []
    with batch_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            state = make_state(question_id=item["id"], question=item["question"], format_hint=item.get("format_hint", ""))
            result_state = app.invoke(state, config={"configurable": {"thread_id": item["id"]}})
            outputs.append(
                {
                    "id": item["id"],
                    "final_answer": result_state.get("final_answer"),
                    "sql": result_state.get("sql", ""),
                    "confidence": result_state.get("confidence", 0.0),
                    "explanation": result_state.get("explanation", ""),
                    "citations": result_state.get("citations", []),
                }
            )

    out_path.write_text("\n".join(json.dumps(o) for o in outputs), encoding="utf-8")
    click.echo(f"Wrote {len(outputs)} answers to {out_path}")
    if router_metrics:
        click.echo(f"Router accuracy: {router_metrics['before']:.2f} -> {router_metrics['after']:.2f}")


if __name__ == "__main__":
    main()
