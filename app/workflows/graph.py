from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, END

from app.workflows.state import GraphState

# exact filenames from your project
from app.agents.planner_agent        import PlannerAgent
from app.agents.text_retrieval_agent import TextRetrievalAgent
from app.agents.figure_agent         import FigureRetrievalAgent
from app.agents.table_agent          import TableRetrievalAgent
from app.agents.reasoning_agent      import ReasoningAgent
from app.agents.gap_agent            import GapAnalysisAgent
from app.agents.comparison_agent     import ComparisonAgent
from app.agents.critic_agent         import CriticAgent
from app.agents.response_agent       import ResponseAgent


# ------------------------------------------------------------------
# Agent singletons
# ------------------------------------------------------------------
planner_agent    = PlannerAgent()
text_agent       = TextRetrievalAgent()
figure_agent     = FigureRetrievalAgent()
table_agent      = TableRetrievalAgent()
reasoning_agent  = ReasoningAgent()
gap_agent        = GapAnalysisAgent()
comparison_agent = ComparisonAgent()
critic_agent     = CriticAgent()
response_agent   = ResponseAgent()


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def planner_node(state: GraphState) -> dict:
    print("\n==================== [NODE] PLANNER ====================")
    return planner_agent(state)


def retrieval_node(state: GraphState) -> dict:
    """
    Text  → SentenceTransformer 384-dim → rag-index/text_chunks
    Figure → CLIP 512-dim              → rag-clip-index/figures
    Table  → SentenceTransformer 384-dim → rag-index/tables

    Only the retrieval agents enabled by the planner run.
    Enabled agents execute in parallel.
    """
    print("\n==================== [NODE] RETRIEVAL ====================")

    plan = state.get("execution_plan", {})
    updates = {}
    futures = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        if plan.get("retrieve_text"):
            futures["text"] = executor.submit(text_agent, state)
        if plan.get("retrieve_figures"):
            futures["figures"] = executor.submit(figure_agent, state)
        if plan.get("retrieve_tables"):
            futures["tables"] = executor.submit(table_agent, state)

        for future in futures.values():
            updates.update(future.result())

    print("\n--- Retrieval Summary ---")
    print(f"  Text Chunks : {len(updates.get('retrieved_text',    []))}")
    print(f"  Figures     : {len(updates.get('retrieved_figures', []))}")
    print(f"  Tables      : {len(updates.get('retrieved_tables',  []))}")

    return updates


def reasoning_node(state: GraphState) -> dict:
    print("\n==================== [NODE] REASONING ====================")
    return reasoning_agent(state)


def analysis_node(state: GraphState) -> dict:
    """
    Gap analysis and comparison run in parallel.
    Only submitted if the execution plan requires them.
    """
    print("\n==================== [NODE] ANALYSIS ====================")

    plan    = state.get("execution_plan", {})
    updates = {}
    futures = {}

    with ThreadPoolExecutor(max_workers=2) as executor:

        if plan.get("run_gap_analysis") or plan.get("needs_gap_analysis"):
            futures["gap"] = executor.submit(gap_agent, state)

        if plan.get("run_comparison") or plan.get("needs_comparison"):
            futures["cmp"] = executor.submit(comparison_agent, state)

        for key, future in futures.items():
            updates.update(future.result())

    if not futures:
        print("[SKIP] No analysis agents required by plan")

    return updates


def critic_node(state: GraphState) -> dict:
    print("\n==================== [NODE] CRITIC ====================")
    plan = state.get("execution_plan", {})
    # Skip critic for simple queries (no comparison or gap analysis)
    if not plan.get("needs_comparison") and not plan.get("needs_gap_analysis") \
            and not plan.get("run_comparison") and not plan.get("run_gap_analysis"):
        print("[SKIP] Critic not needed for simple query")
        return {"critic_output": {"score": 8, "approved": True, "issues": []}}
    return critic_agent(state)


def response_node(state: GraphState) -> dict:
    print("\n==================== [NODE] RESPONSE ====================")
    return response_agent(state)


# ------------------------------------------------------------------
# Graph assembly
# ------------------------------------------------------------------

def build_graph():

    builder = StateGraph(GraphState)

    builder.add_node("planner",   planner_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("reasoning", reasoning_node)
    builder.add_node("analysis",  analysis_node)
    builder.add_node("critic",    critic_node)
    builder.add_node("response",  response_node)

    builder.set_entry_point("planner")

    builder.add_edge("planner",   "retrieval")
    builder.add_edge("retrieval", "reasoning")
    builder.add_edge("reasoning", "analysis")
    builder.add_edge("analysis",  "critic")
    builder.add_edge("critic",    "response")
    builder.add_edge("response",  END)

    return builder.compile()


graph = build_graph()