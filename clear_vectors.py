# clear_vectors.py

from app.vectorstore.pinecone_store import PineconeStore

store = PineconeStore()

store.delete_all()

print("✅ All vectors deleted")