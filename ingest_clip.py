import os
import sys
import re
import base64
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from app.llm.clip_embedder import CLIPEmbedder
from app.vectorstore.pinecone_store_clip import PineconeStoreCLIP


def describe_image_with_gemini(image_path: str) -> str:
    """
    Generate a description for a figure using Gemini.

    WHY generate descriptions even with CLIP:
    - CLIP handles retrieval (finding the right image)
    - Gemini description handles display and LLM context
    - Both stored in metadata together
    - User sees meaningful description in terminal
    - Gemini answer generation uses the description text
    """
    try:
        import google.generativeai as genai
        from dotenv import load_dotenv
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return ""

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")

        ext = image_path.rsplit(".", 1)[-1].lower()
        mime_map = {
            "png":  "image/png",
            "jpg":  "image/jpeg",
            "jpeg": "image/jpeg",
            "webp": "image/webp",
            "gif":  "image/gif"
        }
        mime_type = mime_map.get(ext, "image/png")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        image_part = {
            "mime_type": mime_type,
            "data": base64.b64encode(image_bytes).decode("utf-8")
        }

        prompt = (
            "You are analyzing a figure from a research paper. "
            "Describe what this figure shows in 2 to 4 sentences. "
            "Focus on: what type it is (diagram, chart, graph, "
            "architecture, table, visualization), what concept it "
            "represents, and any key labels or values visible. "
            "Be specific and technical."
        )

        response = model.generate_content([prompt, image_part])
        description = response.text.strip()

        # Reject generic fallback responses
        if len(description) < 20:
            return ""

        return description

    except Exception as e:
        print(f"   [WARN] Gemini description failed for {image_path}: {e}")
        return ""


def parse_figure_metadata_from_filename(
    image_path: str,
    paper_name: str,
    fallback_index: int
) -> dict:
    """
    Parse figure metadata from saved image filenames.

    Supports patterns like:
    - attention_page4_fig2.png
    - page4_fig2.png
    - bert_page3_fig1.jpeg
    """
    filename = os.path.basename(image_path)
    lower = filename.lower()

    page = 0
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
        "description": "",
        "paper_name": paper_name
    }


def collect_images_for_paper(paper_name: str) -> list[dict]:
    """
    Collect all extracted images from:
        data/images/<paper_name>/
    """
    paper_dir = os.path.join("data", "images", paper_name)

    if not os.path.exists(paper_dir):
        print(f"   [WARN] Image folder not found: {paper_dir}")
        return []

    supported = (".png", ".jpg", ".jpeg", ".webp")
    image_files = sorted([
        os.path.join(paper_dir, f)
        for f in os.listdir(paper_dir)
        if f.lower().endswith(supported)
    ])

    figures = []
    for i, image_path in enumerate(image_files, start=1):
        figures.append(
            parse_figure_metadata_from_filename(
                image_path=image_path,
                paper_name=paper_name,
                fallback_index=i
            )
        )

    return figures


def ingest_paper_figures_clip(
    paper_name: str,
    use_gemini_descriptions: bool = True
):
    """
    Full CLIP ingestion pipeline for one paper.

    Steps:
    1. Collect existing images from data/images/<paper_name>/
    2. Optionally generate Gemini descriptions for each image
    3. Embed images with CLIP
    4. Store in rag-clip-index with full metadata
    """
    print(f"\n{'=' * 55}")
    print(f"  CLIP Figure Ingestion: {paper_name}")
    print(f"{'=' * 55}")

    figures = collect_images_for_paper(paper_name)

    if not figures:
        print(f"   [WARN] No images found for '{paper_name}'")
        return

    print(f"   Found {len(figures)} images")

    # ── Step 1: Generate Gemini descriptions ─────────────────────────
    if use_gemini_descriptions:
        print(f"\n   Generating Gemini descriptions...")
        for i, fig in enumerate(figures, 1):
            print(
                f"   [{i}/{len(figures)}] "
                f"Describing: {fig['filename']}"
            )
            description = describe_image_with_gemini(fig["image_path"])
            fig["description"] = description

            if description:
                print(f"   [OK] Got description ({len(description)} chars)")
            else:
                print(f"   [SKIP] No description generated")

    # ── Step 2: CLIP embed images ─────────────────────────────────────
    print(f"\n   CLIP embedding {len(figures)} images...")

    clip_embedder = CLIPEmbedder()
    image_paths   = [fig["image_path"] for fig in figures]

    embeddings, failed_indices = clip_embedder.embed_images_batch(image_paths)

    # Remove failed images
    good_figures    = []
    good_embeddings = []

    for i, fig in enumerate(figures):
        if i not in failed_indices:
            good_figures.append(fig)
            good_embeddings.append(embeddings[i])

    if not good_figures:
        print(f"   [WARN] No valid CLIP embeddings for '{paper_name}'")
        return

    good_embeddings = np.array(good_embeddings)
    print(f"   [OK] Embedded {len(good_figures)} images")

    # ── Step 3: Store in Pinecone ─────────────────────────────────────
    clip_store = PineconeStoreCLIP()

    # Delete old CLIP vectors for this paper
    clip_store.delete_paper(paper_name)

    clip_store.store_figure_embeddings(
        figures=good_figures,
        embeddings=good_embeddings,
        paper_name=paper_name
    )

    print(f"\n   [DONE] {len(good_figures)} CLIP figures stored for '{paper_name}'")


def main():
    """
    Run CLIP ingestion for all papers.
    Reads existing images from data/images/<paper_name>/
    """
    papers = [
        "attention",
        "bert",
        "rag",
        "vit"
    ]

    for paper_name in papers:
        ingest_paper_figures_clip(
            paper_name=paper_name,
            use_gemini_descriptions=True
        )

    print("\n[ALL DONE] CLIP ingestion complete for all papers.")
    print("You can now run: python chat.py")


if __name__ == "__main__":
    main()