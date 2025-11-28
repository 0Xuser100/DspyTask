from __future__ import annotations

import dspy


class RouterSignature(dspy.Signature):
    """Classify whether to use rag, sql, or hybrid."""

    question: str = dspy.InputField()
    route: str = dspy.OutputField(desc="rag | sql | hybrid")


class SQLSignature(dspy.Signature):
    """Generate SQL using the provided plan."""

    question: str = dspy.InputField()
    plan_summary: str = dspy.InputField()
    sql: str = dspy.OutputField(desc="SQLite query text")


class SynthSignature(dspy.Signature):
    """Convert structured results into the required final answer type."""

    question: str = dspy.InputField()
    format_hint: str = dspy.InputField()
    reasoning: str = dspy.OutputField(desc="short answer rationale")
