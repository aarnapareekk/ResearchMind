import os
import time
import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


class PineconeStoreCLIP:
    """
    Separate Pinecone store for CLIP image embeddings.

    WHY separate store:
    - Current rag-index uses 384-dim SentenceTransformer vectors
    - CLIP uses 512-dim vectors
    - Pinecone index dimension is fixed at creation time
    - So figure/image vectors must live in a separate index
    """

    def __init__(self):
        self.api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv(
            "PINECONE_CLIP_INDEX_NAME",
            "rag-clip-index"
        )
        self.dimension = 512
        self.metric = "cosine"

        if not self.api_key:
            raise ValueError("PINECONE_API_KEY not found in .env")

        self.pc = Pinecone(api_key=self.api_key)
        print("[OK] Pinecone CLIP store initialized")

        self._create_index_if_not_exists()
        self.index = self.pc.Index(self.index_name)
        print(f"[OK] Connected to CLIP index: {self.index_name}")

    def _create_index_if_not_exists(self):
        existing = self.pc.list_indexes().names()

        if self.index_name in existing:
            print(f"[OK] CLIP index '{self.index_name}' exists")
            return

        print(f"[..] Creating CLIP index '{self.index_name}'...")
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("[..] Waiting for CLIP index to be ready...")
        while True:
            try:
                desc = self.pc.describe_index(self.index_name)
                if desc.status["ready"]:
                    break
            except Exception:
                pass
            time.sleep(2)

        print("[OK] CLIP index ready!")

    def store_figure_embeddings(
        self,
        figures: list[dict],
        embeddings: np.ndarray,
        paper_name: str,
        batch_size: int = 100
    ):
        """
        Store CLIP image embeddings for figures.

        Expected figure dict keys:
        - image_path
        - page
        - figure_id
        - filename (optional)
        - description (optional)
        """
        if len(figures) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(figures)} figures vs {len(embeddings)} embeddings"
            )

        vectors = []

        for i, (fig, emb) in enumerate(zip(figures, embeddings)):
            page = fig.get("page", 0)
            figure_id = fig.get("figure_id", i)
            image_path = fig.get("image_path", "")
            filename = fig.get("filename", os.path.basename(image_path))
            description = fig.get("description", "")

            vectors.append({
                "id": f"{paper_name}_clip_p{page}_f{figure_id}",
                "values": emb.tolist(),
                "metadata": {
                    "paper_name": paper_name,
                    "image_path": image_path,
                    "filename": filename,
                    "page": page,
                    "figure_id": figure_id,
                    "description": description,
                    "type": "figure_clip"
                }
            })

        print(
            f"   [..] Uploading {len(vectors)} CLIP figure vectors "
            f"for '{paper_name}'"
        )

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(
                vectors=batch,
                namespace="figures"
            )

        print(f"   [OK] Stored {len(vectors)} CLIP figure vectors")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        paper_filter: str = None
    ) -> list[dict]:
        """
        Search CLIP figure vectors.

        Returns figure-style match dicts compatible with display.py
        and retriever.format_context().
        """
        filter_dict = None
        if paper_filter:
            filter_dict = {
                "paper_name": {"$eq": paper_filter}
            }

        results = self.index.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            include_metadata=True,
            namespace="figures",
            filter=filter_dict
        )

        matches = []
        for match in results.matches:
            meta = match.metadata if match.metadata else {}

            matches.append({
                "score": match.score,
                "text": meta.get("description", ""),
                "paper_name": meta.get("paper_name", "unknown"),
                "chunk_index": None,
                "type": meta.get("type", "figure_clip"),
                "image_path": meta.get("image_path"),
                "page": meta.get("page"),
                "figure_id": meta.get("figure_id"),
                "description": meta.get("description"),
                "table_id": None,
                "rows": None,
                "cols": None
            })

        return matches

    def delete_paper(self, paper_name: str):
        """Delete CLIP vectors for one paper."""
        try:
            self.index.delete(
                filter={"paper_name": {"$eq": paper_name}},
                namespace="figures"
            )
            print(f"   [OK] Deleted CLIP vectors for '{paper_name}'")
        except Exception as e:
            print(f"   [WARN] CLIP delete failed: {e}")

    def delete_all(self):
        """Delete all CLIP vectors."""
        try:
            self.index.delete(
                delete_all=True,
                namespace="figures"
            )
            print("[OK] All CLIP vectors deleted")
        except Exception as e:
            print(f"[WARN] CLIP delete_all failed: {e}")

    def get_stats(self):
        """Show CLIP index stats."""
        stats = self.index.describe_index_stats()

        print("\n=== CLIP Index Statistics ===")
        print(f"Total Vectors: {stats.total_vector_count}")

        if hasattr(stats, "namespaces") and stats.namespaces:
            print("\nPer Namespace:")
            for ns, data in stats.namespaces.items():
                print(f"  {ns}: {data.vector_count} vectors")

        return stats