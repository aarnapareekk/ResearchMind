import os
import time
import numpy as np
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# [UNCHANGED] Load environment variables from .env
load_dotenv()


class PineconeStore:
    """
    Multi-paper, multi-namespace Pinecone store.

    Namespaces:
    - text_chunks : searchable text
    - figures     : image descriptions
    - tables      : table content

    Smart behavior:
    - Add new papers without wiping old ones
    - Update existing papers (delete old + add new)
    - Never accidentally delete other papers

    [MULTIMODAL UPGRADE]
    - store_embeddings() now accepts optional metadata_list
      so figures and tables can attach rich metadata
    - search() now returns ALL metadata fields safely
    - Backward compatible with existing text ingestion
    """

    def __init__(self):
        # [UNCHANGED] All initialization logic preserved exactly
        self.api_key = os.getenv("PINECONE_API_KEY")
        self.index_name = os.getenv(
            "PINECONE_INDEX_NAME", "rag-index"
        )
        self.dimension = 384
        self.metric = "cosine"

        if not self.api_key:
            raise ValueError(
                "PINECONE_API_KEY not found in .env"
            )

        self.pc = Pinecone(api_key=self.api_key)
        print("[OK] Pinecone initialized")

        self._create_index_if_not_exists()
        self.index = self.pc.Index(self.index_name)
        print(f"[OK] Connected to: {self.index_name}")

    def _create_index_if_not_exists(self):
        # [UNCHANGED] Index creation logic preserved exactly
        existing = self.pc.list_indexes().names()

        if self.index_name in existing:
            print(f"[OK] Index '{self.index_name}' exists")
            return

        print(f"[..] Creating '{self.index_name}'...")
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        print("[..] Waiting for index to be ready...")
        while True:
            try:
                desc = self.pc.describe_index(self.index_name)
                if desc.status["ready"]:
                    break
            except Exception:
                pass
            time.sleep(2)

        print("[OK] Index ready!")

    def store_embeddings(
        self,
        chunks: list,
        embeddings: list,
        paper_name: str = "unknown",
        namespace: str = "text_chunks",
        batch_size: int = 100,
        # [MULTIMODAL CHANGE]
        # metadata_list is an optional list of dicts, one per chunk.
        # Each dict is MERGED into the default metadata before upload.
        #
        # WHY this design:
        # - Text ingestion passes nothing → works exactly as before
        # - Figure ingestion passes image_path, page, figure_id, description
        # - Table ingestion passes table_id, rows, cols, page
        # - Avoids duplicating this entire function for each modality
        # - merge strategy means defaults are always present as a safety net
        metadata_list: list = None
    ):
        """
        Store chunks with paper metadata in a namespace.

        Args:
            chunks:        list of text strings (or description strings
                           for figures/tables)
            embeddings:    list of numpy arrays, one per chunk
            paper_name:    identifier for the source paper
            namespace:     target Pinecone namespace
                           ("text_chunks", "figures", "tables")
            batch_size:    how many vectors to upsert per API call
            metadata_list: optional list of dicts with extra metadata
                           per chunk. Length must match chunks if provided.

        WHY deterministic IDs:
        - Prevents duplicates on re-run
        - paper_name + namespace + index = unique per vector
        """

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks "
                f"vs {len(embeddings)} embeddings"
            )

        # [MULTIMODAL CHANGE]
        # Validate metadata_list length if caller provided it.
        # Failing early here is better than silent partial uploads
        # or cryptic Pinecone errors downstream.
        if metadata_list is not None and len(metadata_list) != len(chunks):
            raise ValueError(
                f"metadata_list length ({len(metadata_list)}) must match "
                f"chunks length ({len(chunks)})"
            )

        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):

            # [UNCHANGED] Default metadata that all modalities share.
            # This ensures every vector in every namespace always has
            # these base fields, making search() results consistent.
            default_metadata = {
                "text": chunk,
                "chunk_index": i,
                "paper_name": paper_name,
                "type": namespace
            }

            # [MULTIMODAL CHANGE]
            # Merge extra metadata on top of defaults when provided.
            #
            # WHY merge order matters:
            # - We start with defaults (guarantees base fields exist)
            # - Extra metadata from metadata_list is applied on top
            # - If caller passes "text" in metadata_list it will
            #   override the chunk string, which is intentional
            #   (e.g. figure description replaces raw chunk text)
            if metadata_list is not None:
                merged_metadata = {
                    **default_metadata,
                    **metadata_list[i]  # caller overrides take precedence
                }
            else:
                # [BACKWARD COMPATIBLE]
                # Text ingestion path → works exactly as before,
                # no metadata_list needed
                merged_metadata = default_metadata

            vectors.append({
                "id": f"{paper_name}_{namespace}_{i}",
                "values": embedding.tolist(),
                "metadata": merged_metadata
            })

        print(
            f"   [..] Uploading {len(vectors)} vectors "
            f"[{paper_name} -> {namespace}]"
        )

        # [UNCHANGED] Batch upsert logic preserved exactly
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(
                vectors=batch,
                namespace=namespace
            )

        print(f"   [OK] Stored {len(vectors)} vectors")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        namespace: str = "text_chunks",
        paper_filter: str = None
    ) -> list[dict]:
        """
        Search with optional paper filter.

        Args:
            query_embedding: numpy array to search with
            top_k:           number of results to return
            namespace:       which modality namespace to search
            paper_filter:    specific paper name or None for all papers

        Returns:
            list of match dicts with ALL metadata fields.
            Missing fields return None (never raises KeyError).

        [MULTIMODAL CHANGE]
        Previously only extracted: score, text, chunk_index, paper_name, type
        Now extracts ALL metadata fields across all modalities.

        WHY .get(field, None) for every field:
        - Vectors from different namespaces have different metadata shapes
        - A text_chunk vector has no image_path → should return None, not crash
        - A figure vector has no table_id → should return None, not crash
        - This makes the caller's job simple: always the same dict shape
        """

        # [UNCHANGED] Filter construction preserved exactly
        filter_dict = None
        if paper_filter:
            filter_dict = {
                "paper_name": {"$eq": paper_filter}
            }

        # [UNCHANGED] Pinecone query call preserved exactly
        results = self.index.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
            filter=filter_dict
        )

        matches = []
        for match in results.matches:
            # Grab the full metadata dict once for clean access below
            meta = match.metadata if match.metadata else {}

            # [MULTIMODAL CHANGE]
            # Return a unified dict with ALL possible metadata fields.
            #
            # Structure is organized by modality in comments so future
            # contributors know exactly where each field comes from.
            #
            # WHY explicit None defaults (not meta.get("field")):
            # - .get() returns None by default already, but being explicit
            #   here documents the expected schema clearly
            # - Makes it obvious to callers which fields exist per modality
            matches.append({
                # ── Shared fields (all modalities) ──────────────────────
                "score":       match.score,
                "text":        meta.get("text"),         # raw text or description
                "paper_name":  meta.get("paper_name"),
                "chunk_index": meta.get("chunk_index"),
                "type":        meta.get("type"),

                # ── Figure-specific fields (namespace: figures) ──────────
                # Populated when vector came from figure ingestion
                "image_path":  meta.get("image_path"),   # local/remote image path
                "filename":    meta.get("filename"),      # original image filename
                "page":        meta.get("page"),          # page number in PDF
                "figure_id":   meta.get("figure_id"),     # e.g. "fig_3"
                "description": meta.get("description"),   # Gemini-generated caption

                # ── Table-specific fields (namespace: tables) ────────────
                # Populated when vector came from table ingestion
                "table_id":    meta.get("table_id"),      # e.g. "table_2"
                "rows":        meta.get("rows"),           # number of rows
                "cols":        meta.get("cols"),           # number of columns
            })

        return matches

    def delete_paper(self, paper_name: str):
        """
        [UNCHANGED] Delete vectors for ONE specific paper only.

        WHY this approach:
        - Re-ingesting same paper = remove old version first
        - Other papers stay untouched
        - Production-safe operation
        """

        print(f"   [..] Cleaning old vectors for: {paper_name}")

        for ns in ["text_chunks", "figures", "tables"]:
            try:
                self.index.delete(
                    filter={"paper_name": {"$eq": paper_name}},
                    namespace=ns
                )
            except Exception:
                # Namespace might not exist yet → that is fine
                pass

        print(f"   [OK] Old vectors for '{paper_name}' removed")

    def delete_all(self):
        """
        [UNCHANGED] Nuclear option: delete EVERYTHING.
        Use only for clean testing.
        """

        print("[..] Deleting ALL vectors...")

        for ns in ["text_chunks", "figures", "tables"]:
            try:
                self.index.delete(
                    delete_all=True,
                    namespace=ns
                )
            except Exception:
                pass

        print("[OK] All vectors deleted")

    def list_ingested_papers(self) -> list[str]:
        """
        [UNCHANGED] Show which papers are already in Pinecone.

        WHY useful:
        - Avoid re-processing same papers
        - Quick status check
        """

        dummy = np.random.rand(self.dimension).tolist()

        try:
            results = self.index.query(
                vector=dummy,
                top_k=1000,
                include_metadata=True,
                namespace="text_chunks"
            )

            papers = set()
            for match in results.matches:
                paper = match.metadata.get("paper_name")
                if paper:
                    papers.add(paper)

            return sorted(list(papers))

        except Exception:
            return []

    def get_stats(self):
        """[UNCHANGED] Show stats per namespace"""

        print("\n[..] Waiting 5s for stats to sync...")
        time.sleep(5)

        stats = self.index.describe_index_stats()

        print("\n=== Index Statistics ===")
        print(f"Total Vectors: {stats.total_vector_count}")

        if hasattr(stats, 'namespaces') and stats.namespaces:
            print("\nPer Namespace:")
            for ns, data in stats.namespaces.items():
                print(f"  {ns}: {data.vector_count} vectors")

        return stats