import os
import re
import numpy as np

PAPERS_DIR = "data/papers"
IMAGES_DIR = "data/images"


def _parse_figure_metadata(image_path: str, paper_name: str, fallback_index: int) -> dict:
    filename = os.path.basename(image_path)
    lower    = filename.lower()
    page     = 0
    figure_id = fallback_index

    page_match = re.search(r"page(\d+)", lower)
    fig_match  = re.search(r"fig(?:ure)?(\d+)", lower)

    if page_match:
        page = int(page_match.group(1))
    if fig_match:
        figure_id = int(fig_match.group(1))

    return {
        "image_path": image_path,
        "filename":   filename,
        "page":       page,
        "figure_id":  figure_id,
        "description": f"Figure {figure_id} from page {page} of {paper_name}",
        "paper_name": paper_name
    }


def _collect_images(paper_name: str) -> list[dict]:
    paper_dir = os.path.join(IMAGES_DIR, paper_name)
    if not os.path.exists(paper_dir):
        return []

    supported = (".png", ".jpg", ".jpeg", ".webp")
    image_files = sorted([
        os.path.join(paper_dir, f)
        for f in os.listdir(paper_dir)
        if f.lower().endswith(supported)
    ])

    return [
        _parse_figure_metadata(path, paper_name, i)
        for i, path in enumerate(image_files, start=1)
    ]


def ingest_paper(pdf_path: str) -> dict:
    from app.ingestion.pdf_extractor import PDFExtractor
    from app.retrieval.chunker import TextChunker
    from app.llm.embeddings import EmbeddingGenerator
    from app.vectorstore.pinecone_store import PineconeStore
    from app.llm.clip_embedder import CLIPEmbedder
    from app.vectorstore.pinecone_store_clip import PineconeStoreCLIP

    paper_name = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"\n[INGEST] Starting ingestion for: {paper_name}")

    extractor   = PDFExtractor()
    chunker     = TextChunker()
    embedder    = EmbeddingGenerator()
    store       = PineconeStore()

    stats = {"paper": paper_name, "text_chunks": 0, "images": 0, "tables": 0}

    # Remove old vectors for this paper
    store.delete_paper(paper_name)

    # ── Text ──────────────────────────────────────────────────────
    try:
        text = extractor.extract_text(pdf_path)
        if text.strip():
            chunks     = chunker.chunk_text(text)
            embeddings = embedder.generate_embeddings(chunks)
            store.store_embeddings(chunks=chunks, embeddings=embeddings,
                                   paper_name=paper_name, namespace="text_chunks")
            stats["text_chunks"] = len(chunks)
            print(f"[INGEST] Text chunks stored: {len(chunks)}")
    except Exception as e:
        print(f"[INGEST][ERROR] Text: {e}")

    # ── Images (extract to disk) ───────────────────────────────────
    try:
        images = extractor.extract_images(pdf_path, IMAGES_DIR)
        stats["images"] = len(images)
        print(f"[INGEST] Images extracted: {len(images)}")
    except Exception as e:
        print(f"[INGEST][ERROR] Images: {e}")

    # ── Tables ────────────────────────────────────────────────────
    try:
        tables = extractor.extract_tables(pdf_path)
        if tables:
            table_texts    = [t["text"] for t in tables]
            table_metadata = [
                {"table_id": t.get("table_id"), "rows": t.get("rows"),
                 "cols": t.get("cols"), "page": t.get("page")}
                for t in tables
            ]
            table_embeddings = embedder.generate_embeddings(table_texts)
            store.store_embeddings(chunks=table_texts, embeddings=table_embeddings,
                                   paper_name=paper_name, namespace="tables",
                                   metadata_list=table_metadata)
            stats["tables"] = len(tables)
            print(f"[INGEST] Tables stored: {len(tables)}")
    except Exception as e:
        print(f"[INGEST][ERROR] Tables: {e}")

    # ── CLIP figures ──────────────────────────────────────────────
    try:
        clip_embedder = CLIPEmbedder()
        clip_store    = PineconeStoreCLIP()
        figures       = _collect_images(paper_name)

        if figures:
            clip_store.delete_paper(paper_name)
            image_paths = [f["image_path"] for f in figures]
            embeddings, failed = clip_embedder.embed_images_batch(image_paths)

            good_figures    = [f for i, f in enumerate(figures) if i not in failed]
            good_embeddings = np.array([embeddings[i] for i in range(len(figures)) if i not in failed])

            if good_figures:
                clip_store.store_figure_embeddings(
                    figures=good_figures,
                    embeddings=good_embeddings,
                    paper_name=paper_name
                )
                print(f"[INGEST] CLIP figures stored: {len(good_figures)}")
    except Exception as e:
        print(f"[INGEST][ERROR] CLIP figures: {e}")

    print(f"[INGEST] Done: {paper_name} | {stats}")
    return stats
