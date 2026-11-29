from app.llm.gemini_client import llm
from app.workflows.state import GraphState


GAP_ANALYSIS_PROMPT = """
You are an expert Research Gap Analysis Agent.

Produce a concise, evidence-based gap analysis using ONLY the retrieved context below.

CRITICAL RULES:
- Focus only on limitations, weaknesses, or future directions that are clearly supported by the retrieved text.
- Do not invent missing facts or speculate beyond the context.
- If the retrieved context does not support a gap analysis, say so briefly.
- Keep the response short and specific.
- Mention paper names only when they directly support the point.

Structure your response exactly as:

## Identified Limitations
- <specific limitation with paper reference>

## Open Research Problems
- <specific open problem>

## Future Directions
- <concrete actionable suggestion>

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
""".strip()


class GapAnalysisAgent:

    def __init__(self):
        pass

    def __call__(self, state: GraphState) -> dict:

        print("\n========== GAP ANALYSIS AGENT ==========")

        query            = state["query"]
        reasoning_output = state.get("reasoning_output", "")
        retrieved_text   = state.get("retrieved_text", [])

        text_context = self._build_text_context(retrieved_text)

        prompt = GAP_ANALYSIS_PROMPT.format(
            query            = query,
            reasoning_output = reasoning_output,
            text_context     = text_context
        )

        response = llm.invoke(prompt)
        output   = response.content.strip()

        print("[OK] Gap analysis complete")

        return {"gap_analysis_output": output}

    def _build_text_context(self, chunks: list) -> str:

        if not chunks:
            return "No text retrieved."

        return "\n".join(
            f"[{c.get('paper_name', 'Unknown')}] "
            f"(score={c.get('score', 0.0):.3f})\n"
            f"{c.get('text', '').strip()}\n"
            for c in chunks
        )