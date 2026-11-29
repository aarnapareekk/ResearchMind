import json
import re

from app.llm.gemini_client import llm
from app.prompts.planner_prompt import PLANNER_PROMPT
from app.workflows.state import GraphState


class PlannerAgent:

    def __init__(self):
        self.llm = llm

    def __call__(self, state: GraphState) -> dict:

        print("\n========== PLANNER AGENT ==========")

        prompt = PLANNER_PROMPT.format(query=state["query"])

        response = self.llm.generate(prompt)

        print("============== RESPONSE OBJECT ==============")
        print(response)
        print(vars(response))
        print("=============================================")

        raw = response.text

        print("============== RAW RESPONSE ==============")
        print(repr(raw))
        print("==========================================")

        print("\n========== GROK RESPONSE ==========")
        print(raw)
        print("===================================")

        # -------------------------------------------------------
        # Extract JSON safely
        # -------------------------------------------------------

        # Case 1: ```json ... ```
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()

        # Case 2: ``` ... ```
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        # Case 3: Response contains text before/after JSON
        else:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw = match.group(0)

        print("\n========== JSON TO PARSE ==========")
        print(raw)
        print("===================================")

        try:
            plan = json.loads(raw)

        except json.JSONDecodeError as e:
            print("\n========== JSON ERROR ==========")
            print(e)
            print("Raw response:")
            print(raw)
            print("===============================")

            raise ValueError(
                "Planner returned invalid JSON.\n\n"
                f"Grok response:\n{raw}"
            )

        plan = self._normalize_plan(plan, state)

        print("\n========== EXECUTION PLAN ==========")
        print(json.dumps(plan, indent=2))
        print("====================================")

        return {
            "execution_plan": plan
        }

    def _normalize_plan(self, plan: dict, state: GraphState) -> dict:

        if not isinstance(plan, dict):
            raise ValueError("Planner output must be a JSON object.")

        if "run_comparison" in plan:
            plan["needs_comparison"] = bool(plan.pop("run_comparison"))

        if "run_gap_analysis" in plan:
            plan["needs_gap_analysis"] = bool(plan.pop("run_gap_analysis"))

        if "reasoning" in plan:
            plan["reasoning_strategy"] = plan.pop("reasoning")

        plan["retrieve_text"] = bool(plan.get("retrieve_text", True))
        plan["retrieve_figures"] = bool(plan.get("retrieve_figures", False))
        plan["retrieve_tables"] = bool(plan.get("retrieve_tables", False))

        plan["needs_comparison"] = bool(
            plan.get("needs_comparison", False)
        )

        plan["needs_gap_analysis"] = bool(
            plan.get("needs_gap_analysis", False)
        )

        plan["reasoning_strategy"] = plan.get(
            "reasoning_strategy",
            "summarize"
        )

        retrieval_focus = plan.get("retrieval_focus")

        if isinstance(retrieval_focus, str):
            retrieval_focus = [retrieval_focus]

        if not isinstance(retrieval_focus, list) or not retrieval_focus:
            retrieval_focus = [state.get("query", "research paper")]

        plan["retrieval_focus"] = retrieval_focus

        return plan