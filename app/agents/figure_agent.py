from app.retrieval.retriever import get_retriever
from app.workflows.state import GraphState


class FigureRetrievalAgent:

    def __init__(self):
        self.retriever = get_retriever()

    def __call__(self, state: GraphState) -> dict:

        plan = state["execution_plan"]

        if not plan.get("retrieve_figures"):
            print("[SKIP] Figure Retrieval")
            return {}

        print("\n========== FIGURE RETRIEVAL ==========")

        query = " ".join(plan["retrieval_focus"])

        results = self.retriever.retrieve(
            query=query,
            namespaces=["figures"]
        )

        figures = results.get("figures", [])

        print(f"[OK] Retrieved {len(figures)} figures")

        for i, fig in enumerate(figures, start=1):
            print(
                f"   Figure {i}: [{fig.get('paper_name')}] "
                f"page={fig.get('page')} "
                f"id={fig.get('figure_id')} "
                f"score={fig.get('score', 0.0):.3f}"
            )

        return {"retrieved_figures": figures}