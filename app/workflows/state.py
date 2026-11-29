from typing import TypedDict


class GraphState(TypedDict, total=False):
    # -----------------------------
    # User Input
    # -----------------------------
    query: str

    # -----------------------------
    # Planner Output
    # -----------------------------
    execution_plan: dict

    # -----------------------------
    # Retrieved Context
    # -----------------------------
    retrieved_text: list
    retrieved_figures: list
    retrieved_tables: list

    # -----------------------------
    # Generated Outputs
    # -----------------------------
    reasoning_output: str
    comparison_output: str
    gap_analysis_output: str
    critic_output: str

    # -----------------------------
    # Final Answer
    # -----------------------------
    final_answer: str