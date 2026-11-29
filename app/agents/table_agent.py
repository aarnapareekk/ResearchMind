from app.retrieval.retriever import get_retriever
from app.workflows.state import GraphState


class TableRetrievalAgent:

    def __init__(self):
        self.retriever = get_retriever()

    def __call__(self, state: GraphState) -> dict:

        plan = state["execution_plan"]

        if not plan.get("retrieve_tables"):
            print("[SKIP] Table Retrieval")
            return {}

        print("\n========== TABLE RETRIEVAL ==========")

        query = " ".join(plan["retrieval_focus"])

        results = self.retriever.retrieve(
            query=query,
            namespaces=["tables"]
        )

        tables = results.get("tables", [])

        print(f"[OK] Retrieved {len(tables)} tables")

        for i, tbl in enumerate(tables, start=1):
            print(
                f"   Table {i}: [{tbl.get('paper_name')}] "
                f"page={tbl.get('page')} "
                f"id={tbl.get('table_id')} "
                f"rows={tbl.get('rows')} "
                f"cols={tbl.get('cols')} "
                f"score={tbl.get('score', 0.0):.3f}"
            )

        return {"retrieved_tables": tables}