from app.retrieval.retriever import Retriever
from app.llm.generator import Generator


query = input("\nAsk a question: ")

retriever = Retriever()

results = retriever.retrieve(
    query,
    top_k=5
)
print(results)
generator = Generator()

answer = generator.generate_answer(
    query,
    results
)

print("\n")
print("=" * 60)
print("ANSWER")
print("=" * 60)
print(answer)