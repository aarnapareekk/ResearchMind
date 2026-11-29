from app.llm.gemini_client import llm
from app.workflows.state import GraphState


REASONING_PROMPT = """
You are an expert AI Research Assistant for research papers.

Your job is to produce a concise, precise reasoning answer using ONLY the retrieved context below.

Reasoning strategy for this query: {strategy}

CRITICAL RULES:
- Use only information that is directly supported by the retrieved context.
- Do not invent facts, assumptions, or missing details.
- If the retrieved context is weak or irrelevant, say so briefly.
- Be concise: prefer a short, focused answer over a long generic one.
- Keep the response tightly aligned to the user's question.
- Only include figures if they are clearly relevant to the question.
- Only include tables if they provide meaningful evidence for the answer.
- Ignore irrelevant figures or tables and do not mention them as if they were important.
- When figures are relevant, explain what they illustrate in one short sentence.
- When tables are relevant, summarize the most important values or comparisons briefly.
- Reference paper names and figure/table IDs only when they help answer the question.
- Use short sections or bullet points rather than long prose.

====================================================
USER QUESTION
{query}
====================================================
RETRIEVED TEXT
{text_context}
====================================================
RETRIEVED FIGURES
{figure_context}
====================================================
RETRIEVED TABLES
{table_context}
====================================================

Produce a concise, evidence-based reasoning output now.
""".strip()


class ReasoningAgent:

    def __init__(self):
        pass

    def __call__(self, state: GraphState) -> dict:      # ← was run()

        print("\n========== REASONING AGENT ==========")

        query    = state["query"]
        plan     = state.get("execution_plan", {})
        strategy = plan.get("reasoning_strategy", "analyze")

        text_context   = self._build_text_context(
            state.get("retrieved_text", [])
        )
        figure_context = self._build_figure_context(
            state.get("retrieved_figures", [])
        )
        table_context  = self._build_table_context(
            state.get("retrieved_tables", [])
        )

        prompt = REASONING_PROMPT.format(
            strategy       = strategy,
            query          = query,
            text_context   = text_context,
            figure_context = figure_context,
            table_context  = table_context
        )

        response = llm.invoke(prompt)
        output   = response.content.strip()

        print("[OK] Reasoning complete")

        return {"reasoning_output": output}

    # ------------------------------------------------------------------
    # Context Builders
    # ------------------------------------------------------------------

    def _build_text_context(self, chunks: list) -> str:

        if not chunks:
            return "No relevant text retrieved."

        lines = []

        for i, chunk in enumerate(chunks, start=1):
            lines.append(
                f"--- Text Chunk {i} ---\n"
                f"Paper : {chunk.get('paper_name', 'Unknown')}\n"
                f"Score : {chunk.get('score', 0.0):.3f}\n"
                f"{chunk.get('text', '').strip()}\n"
            )

        return "\n".join(lines)

    def _build_figure_context(self, figures: list) -> str:

        if not figures:
            return "No relevant figures retrieved."

        lines = []

        for i, fig in enumerate(figures, start=1):
            lines.append(
                f"--- Figure {i} ---\n"
                f"Paper       : {fig.get('paper_name', 'Unknown')}\n"
                f"Figure ID   : {fig.get('figure_id', 'N/A')}\n"
                f"Page        : {fig.get('page', 'N/A')}\n"
                f"Description : {fig.get('description', 'No description available').strip()}\n"
            )

        return "\n".join(lines)

    def _build_table_context(self, tables: list) -> str:

        if not tables:
            return "No relevant tables retrieved."

        lines = []

        for i, table in enumerate(tables, start=1):
            lines.append(
                f"--- Table {i} ---\n"
                f"Paper       : {table.get('paper_name', 'Unknown')}\n"
                f"Table ID    : {table.get('table_id', 'N/A')}\n"
                f"Page        : {table.get('page', 'N/A')}\n"
                f"Text        : {table.get('text', '').strip()}\n"
            )

        return "\n".join(lines)