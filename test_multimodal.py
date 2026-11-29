from app.retrieval.retriever import Retriever

retriever = Retriever()

query = input("Query: ")

results = retriever.retrieve_multimodal(query)

print("\n========== TEXT ==========")
for r in results["text"]:
    print(r)

print("\n========== FIGURES ==========")
for r in results["figures"]:
    print(r)

print("\n========== TABLES ==========")
for r in results["tables"]:
    print(r)