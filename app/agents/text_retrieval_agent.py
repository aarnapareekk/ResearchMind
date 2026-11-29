from app.retrieval.retriever import get_retriever
from app.workflows.state import GraphState


class TextRetrievalAgent:

    def __init__(self):
        self.retriever = get_retriever()

    def __call__(self, state: GraphState) -> dict:

        plan = state["execution_plan"]

        if not plan.get("retrieve_text"):
            print("[SKIP] Text Retrieval")
            return {}

        print("\n========== TEXT RETRIEVAL ==========")

        query = " ".join(plan["retrieval_focus"])

        results = self.retriever.retrieve(
            query=query,
            namespaces=["text_chunks"]
        )

        text_chunks = results.get("text_chunks", [])

        print(f"[OK] Retrieved {len(text_chunks)} text chunks")

        return {"retrieved_text": text_chunks}