import json

from app.llm.gemini_client import llm
from app.workflows.state import GraphState


CRITIC_PROMPT = """
You are a strict Research Quality Critic.

Evaluate the outputs below against the user question.

Scoring criteria:
- 9–10 : Complete, accurate, well-structured, fully answers the question
- 7–8  : Mostly complete with minor gaps
- 5–6  : Partially answers, missing important aspects
- 1–4  : Inaccurate, hallucinated, or very incomplete

Return ONLY a valid JSON object — no markdown, no explanation:

{{
    "score"   : <integer 1–10>,
    "approved": <true if score >= 7, else false>,
    "issues"  : ["specific issue 1", "specific issue 2"]
}}

If there are no issues, return an empty list for issues.

====================================================
USER QUESTION
{query}
====================================================
REASONING OUTPUT
{reasoning_output}
====================================================
GAP ANALYSIS OUTPUT
{gap_analysis_output}
====================================================
COMPARISON OUTPUT
{comparison_output}
====================================================
""".strip()


class CriticAgent:

    def __init__(self):
        pass

    def __call__(self, state: GraphState) -> dict:

        print("\n========== CRITIC AGENT ==========")

        prompt = CRITIC_PROMPT.format(
            query               = state["query"],
            reasoning_output    = state.get("reasoning_output", "Not generated."),
            gap_analysis_output = state.get("gap_analysis_output", "Not requested."),
            comparison_output   = state.get("comparison_output",   "Not requested.")
        )

        response = llm.invoke(prompt)
        raw      = response.content.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        critic_result = json.loads(raw.strip())

        print(f"[OK] Score    : {critic_result.get('score')}/10")
        print(f"     Approved : {critic_result.get('approved')}")

        issues = critic_result.get("issues", [])
        if issues:
            for issue in issues:
                print(f"     Issue    : {issue}")

        return {"critic_output": critic_result}