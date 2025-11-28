# Retail Analytics Copilot (DSPy + LangGraph)

Local hybrid agent for Northwind that mixes RAG over `docs/` with SQL over `data/northwind.sqlite`. Built and installed with **uv**.

## Quick start (uv)
- `uv sync` (installs deps into `.venv`; Python 3.12 assumed).
- (Optional) refresh DB: `curl -L -o data/northwind.sqlite https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db`.
- Run the provided batch: `uv run python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl`.
- Outputs are JSONL per contract; traces land in `logs/trace.jsonl`.

## Graph shape (7 nodes + repair)
- Router (DSPy) → Retriever (TF-IDF chunks with chunk IDs) → Planner (dates/entities/KPI) → SQL builder → Executor → Repair loop (up to 2 retries on SQL error) → Synthesizer (formats + citations + confidence).  
- LangGraph `StateGraph` with `MemorySaver` checkpointer; per-run thread IDs from the CLI keep the trace replayable.

## DSPy optimization
- Optimized component: **Router** via `BootstrapFewShot` (6 labeled demos, no external LM calls).
- Metric (route accuracy on tiny train split): **0.33 → 1.00** after compiling; demos are baked into the compiled router used at runtime.

## Assumptions & notes
- The downloaded Northwind uses 2012–2023 dates. Campaigns labeled “1997” are evaluated against the first full year (`strftime('%Y') = '2013'`) with month filters (June for Summer, December for Winter).
- Gross margin uses the doc rule: `CostOfGoods ≈ 0.7 * UnitPrice`; revenue uses `UnitPrice * Quantity * (1 - Discount)`.
- No external LLM needed; routing/synthesis are rule-based with DSPy few-shot help.

## Files of interest
- `run_agent_hybrid.py` (CLI), `graph_hybrid.py` (LangGraph), `agent/` (router, planner, SQL, synth), `rag/retrieval.py`, `tools/sqlite_tool.py`.
- `sample_questions_hybrid_eval.jsonl` (eval set) and generated `outputs_hybrid.jsonl`.
