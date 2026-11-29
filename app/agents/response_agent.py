from app.llm.gemini_client import llm
from app.workflows.state import GraphState


RESPONSE_PROMPT = """
You are a Research Communication Agent.

Synthesize the analysis outputs below into a single, polished, user-facing answer.

CRITICAL RULES:
- Write for a technically informed audience.
- Be concise, direct, and helpful.
- Aim for the sweet spot: not too long, not too short.
- Prefer a compact answer with a few clear bullets or short sections.
- Do not be verbose or repetitive.
- Keep the answer tightly focused on the user's question.
- Naturally integrate reasoning, comparison, and gap analysis only where they add value.
- If the critic flagged issues, acknowledge them briefly and adjust the answer accordingly.
- When figures were retrieved, reference them by paper and figure ID only if they meaningfully support the answer.
- When tables were retrieved, cite specific numbers and paper names only when they are important.
- Never invent facts not present in the provided outputs.

====================================================
USER QUESTION
{query}
====================================================
REASONING OUTPUT
{reasoning_output}
====================================================
COMPARISON OUTPUT
{comparison_output}
====================================================
GAP ANALYSIS OUTPUT
{gap_analysis_output}
====================================================
CRITIC FEEDBACK
Score    : {score}/10
Approved : {approved}
Issues   : {issues}
====================================================

Produce the final answer now, in a concise and well-structured form.
""".strip()


class ResponseAgent:

    def __init__(self):
        pass

    def __call__(self, state: GraphState) -> dict:

        print("\n========== RESPONSE AGENT ==========")

        critic_output = state.get("critic_output", {})

        issues     = critic_output.get("issues", [])
        issues_str = (
            "\n".join(f"- {issue}" for issue in issues)
            if issues
            else "None"
        )

        prompt = RESPONSE_PROMPT.format(
            query               = state["query"],
            reasoning_output    = state.get("reasoning_output",    "Not generated."),
            comparison_output   = state.get("comparison_output",   "Not requested."),
            gap_analysis_output = state.get("gap_analysis_output", "Not requested."),
            score               = critic_output.get("score",    "N/A"),
            approved            = critic_output.get("approved", False),
            issues              = issues_str
        )

        response     = llm.invoke(prompt)
        final_answer = response.content.strip()

        print("[OK] Final response generated")

        return {"final_answer": final_answer}