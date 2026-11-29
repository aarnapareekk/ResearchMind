from app.retrieval.retriever import Retriever

retriever = Retriever()

results = retriever.retrieve(
    query="What is this document about?",
    top_k=3
)

print("\n📄 Retrieved Results\n")

for result in results:
    print("=" * 60)
    print("Score:", result["score"])
    print("Chunk Index:", result["chunk_index"])
    print("Text:")
    print(result["text"])