from app.llm.gemini_client import llm
from app.workflows.state import GraphState


COMPARISON_PROMPT = """
You are an expert Research Comparison Agent.

Produce a concise, evidence-based comparison using ONLY the retrieved context below.

CRITICAL RULES:
- Compare only the methods, models, or papers that are relevant to the user's question.
- Use only facts supported by the retrieved text and tables.
- Do not invent results, numbers, or rankings.
- If the retrieved context is weak or unrelated, say so briefly.
- Prefer a short comparison over a long generic one.
- Only include tables if they provide meaningful evidence for the comparison.
- Ignore irrelevant details and avoid listing unrelated papers.

Structure your response exactly as:

## Methods / Papers Being Compared
- <name each one>

## Comparison Table
| Aspect | Method A | Method B | ... |
|--------|----------|----------|-----|

## Key Differences
- <most important differences with paper references>

## Conclusion
- <which performs better and why, based on evidence>

====================================================
USER QUESTION
{query}
====================================================
REASONING OUTPUT
{reasoning_output}
====================================================
RETRIEVED TEXT
{text_context}
====================================================
RETRIEVED TABLES
{table_context}
====================================================
""".strip()


class ComparisonAgent:

    def __init__(self):
        pass

    def __call__(self, state: GraphState) -> dict:

        print("\n========== COMPARISON AGENT ==========")

        query            = state["query"]
        reasoning_output = state.get("reasoning_output", "")
        retrieved_text   = state.get("retrieved_text", [])
        retrieved_tables = state.get("retrieved_tables", [])

        text_context  = self._build_text_context(retrieved_text)
        table_context = self._build_table_context(retrieved_tables)

        prompt = COMPARISON_PROMPT.format(
            query            = query,
            reasoning_output = reasoning_output,
            text_context     = text_context,
            table_context    = table_context
        )

        response = llm.invoke(prompt)
        output   = response.content.strip()

        print("[OK] Comparison complete")

        return {"comparison_output": output}

    def _build_text_context(self, chunks: list) -> str:

        if not chunks:
            return "No text retrieved."

        return "\n".join(
            f"[{c.get('paper_name', 'Unknown')}] "
            f"(score={c.get('score', 0.0):.3f})\n"
            f"{c.get('text', '').strip()}\n"
            for c in chunks
        )

    def _build_table_context(self, tables: list) -> str:

        if not tables:
            return "No tables retrieved."

        return "\n".join(
            f"[{t.get('paper_name', 'Unknown')}] "
            f"Table {t.get('table_id', 'N/A')} | "
            f"Page {t.get('page', 'N/A')} | "
            f"{t.get('rows', '?')}×{t.get('cols', '?')} "
            f"(score={t.get('score', 0.0):.3f})\n"
            f"{t.get('text', '').strip()}\n"
            for t in tables
        )