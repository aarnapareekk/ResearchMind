import os
from app.ingestion.pdf_extractor import PDFExtractor
from app.retrieval.chunker import TextChunker
from app.llm.embeddings import EmbeddingGenerator
from app.vectorstore.pinecone_store import PineconeStore
from vision import VisionAnalyzer


class IngestionPipeline:
    """
    Multi-paper multimodal ingestion pipeline.

    Smart behavior:
    - Adds new papers
    - Updates existing papers (delete + re-add)
    - Never wipes everything
    """

    def __init__(self):
        print("\n[..] Initializing Ingestion Pipeline...")

        self.extractor = PDFExtractor()
        self.chunker = TextChunker()
        self.embedder = EmbeddingGenerator()
        self.vector_store = PineconeStore()

        try:
            self.vision = VisionAnalyzer()
            print("[OK] Vision Analyzer initialized")
        except Exception as e:
            self.vision = None
            print(f"[WARN] Vision unavailable: {e}")

        print("[OK] Ingestion Pipeline ready!\n")

    def ingest_paper(self, pdf_path):
        """Ingest one paper, replacing if exists"""

        paper_name = os.path.splitext(
            os.path.basename(pdf_path)
        )[0]

        print(f"\n{'='*50}")
        print(f"Ingesting: {paper_name}")
        print(f"{'='*50}")

        # Remove old version of THIS paper only
        self.vector_store.delete_paper(paper_name)

        stats = {
            "paper": paper_name,
            "text_chunks": 0,
            "images": 0,
            "tables": 0
        }

        # ---- TEXT ----
        print("\n[1/3] Processing Text...")
        try:
            text = self.extractor.extract_text(pdf_path)

            if text.strip():
                chunks = self.chunker.chunk_text(text)
                print(f"   Chunks: {len(chunks)}")

                embeddings = self.embedder.generate_embeddings(
                    chunks
                )

                self.vector_store.store_embeddings(
                    chunks=chunks,
                    embeddings=embeddings,
                    paper_name=paper_name,
                    namespace="text_chunks"
                )

                stats["text_chunks"] = len(chunks)

        except Exception as e:
            print(f"   [ERROR] Text: {e}")

        # ---- IMAGES ----
        print("\n[2/3] Processing Images...")
        try:
            images = self.extractor.extract_images(
                pdf_path,
                "data/images"
            )

            if images:
                image_texts = []
                figure_metadata = []

                for img in images:
                    image_path = img.get("path", "")
                    filename = img.get("filename", "")
                    page = img.get("page")
                    figure_id = img.get("figure_id")
                    caption = None 

                    if self.vision:
                        try:
                            caption = self.vision.analyze_image(image_path)
                        except Exception as e:
                            print(f"   [WARN] Image caption failed for {image_path}: {e}")

                    if not caption:
                        caption = (
                            f"Figure {figure_id} from page {page} "
                            f"of paper {paper_name}"
                        )

                    image_texts.append(caption)

                    figure_metadata.append({
                        "image_path": image_path,
                        "filename": filename,
                        "page": page,
                        "figure_id": figure_id,
                        "paper_name": paper_name,
                        "description": caption,
                        "text": caption,
                        "modality": "figure"
                    })

                image_embeddings = (
                    self.embedder.generate_embeddings(
                        image_texts
                    )
                )

                self.vector_store.store_embeddings(
                    chunks=image_texts,
                    embeddings=image_embeddings,
                    paper_name=paper_name,
                    namespace="figures",
                    metadata_list=figure_metadata
                )

            stats["images"] = len(images)

        except Exception as e:
            print(f"   [ERROR] Images: {e}")

        # ---- TABLES ----
        print("\n[3/3] Processing Tables...")
        try:
            tables = self.extractor.extract_tables(pdf_path)

            if tables:
                table_texts = [t["text"] for t in tables]
                table_metadata = [
                    {
                        "table_id": t.get("table_id"),
                        "rows": t.get("rows"),
                        "cols": t.get("cols"),
                        "page": t.get("page")
                    }
                    for t in tables
                ]

                table_embeddings = (
                    self.embedder.generate_embeddings(
                        table_texts
                    )
                )

                self.vector_store.store_embeddings(
                    chunks=table_texts,
                    embeddings=table_embeddings,
                    paper_name=paper_name,
                    namespace="tables",
                    metadata_list=table_metadata
                )

            stats["tables"] = len(tables)

        except Exception as e:
            print(f"   [ERROR] Tables: {e}")

        print(f"\n[DONE] {paper_name}")
        print(f"   Text chunks: {stats['text_chunks']}")
        print(f"   Images:      {stats['images']}")
        print(f"   Tables:      {stats['tables']}")

        return stats

    def ingest_all_papers(self, papers_folder="data/papers"):
        """Ingest ALL PDFs, preserving existing data"""

        if not os.path.exists(papers_folder):
            raise FileNotFoundError(
                f"Folder not found: {papers_folder}"
            )

        pdf_files = [
            f for f in os.listdir(papers_folder)
            if f.endswith(".pdf")
        ]

        if not pdf_files:
            raise ValueError(
                f"No PDFs in {papers_folder}"
            )

        # Check what's already ingested
        existing = self.vector_store.list_ingested_papers()

        if existing:
            print(f"\n[INFO] Already in Pinecone "
                  f"({len(existing)} papers):")
            for p in existing:
                print(f"   - {p}")
        else:
            print("\n[INFO] No papers in Pinecone yet")

        print(f"\nFound {len(pdf_files)} papers to process:")
        for pdf in pdf_files:
            print(f"   - {pdf}")

        all_stats = []

        for pdf_file in pdf_files:
            pdf_path = os.path.join(papers_folder, pdf_file)
            stats = self.ingest_paper(pdf_path)
            all_stats.append(stats)

        # Summary
        print(f"\n{'='*50}")
        print("INGESTION COMPLETE")
        print(f"{'='*50}")

        total_chunks = sum(s["text_chunks"] for s in all_stats)
        total_images = sum(s["images"] for s in all_stats)
        total_tables = sum(s["tables"] for s in all_stats)

        print(f"Papers processed:  {len(all_stats)}")
        print(f"Total text chunks: {total_chunks}")
        print(f"Total images:      {total_images}")
        print(f"Total tables:      {total_tables}")

        self.vector_store.get_stats()

        return all_stats