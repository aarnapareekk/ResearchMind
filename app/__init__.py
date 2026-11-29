import os
import uuid
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
load_dotenv()
class PineconeStore:
    def __init__(self):
        # Direct connection with your API key
        self.pc = Pinecone(
            api_key=os.environ.get("PINECONE_API_KEY")
        )
        self.index_name = "rag-index"
        self.dimension = 384
        self.metric = "cosine"
        # Create index if not exists
        self._create_index_if_not_exists()

        # Connect to index
        self.index = self.pc.Index(self.index_name)
        print(f"✅ Connected to Pinecone index: {self.index_name}")





        