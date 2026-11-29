from functools import lru_cache
from pathlib import Path


# ── Lazy initialization so FastAPI can start quickly ───────────────
@lru_cache(maxsize=1)
def _get_graph():
    from app.workflows.graph import graph

    return graph


# ── Image directory ───────────────────────────────────────────────
# This MUST match the directory mounted in api/main.py.
# If main.py mounts Path("data/images"), set the same here.
IMAGES_DIR = Path("data/images").resolve()


def _disk_path_to_url(disk_path: str) -> str:
    """
    Convert any disk path to a FastAPI /images/... URL.

    Handles all three formats your retriever might return:

      Format A — absolute Windows path:
        C:/project/data/images/attention/fig1.png
        → /images/attention/fig1.png

      Format B — relative path from project root:
        data/images/attention/fig1.png
        → /images/attention/fig1.png

      Format C — relative path already under images dir:
        attention/fig1.png
        → /images/attention/fig1.png

    The browser then fetches:
        http://localhost:8000/images/attention/fig1.png

    WHY .as_posix():
        Windows Path uses backslashes. URLs always use
        forward slashes. .as_posix() converts correctly
        on all platforms.
    """
    if not disk_path:
        return ""

    try:
        # Resolve to absolute path so relative_to() works
        # regardless of what the current working directory is
        abs_path = Path(disk_path).resolve()

        # Make relative to the mounted images directory
        rel_path = abs_path.relative_to(IMAGES_DIR)

        # Build the URL — always forward slashes
        return f"/images/{rel_path.as_posix()}"

    except ValueError:
        # relative_to() raises ValueError if abs_path is not
        # under IMAGES_DIR. This means the stored path uses a
        # different root than what we are mounting.
        #
        # Fallback: extract just the paper/filename portion
        # by taking the last two path components.
        # e.g. data/images/attention/fig1.png → attention/fig1.png
        parts = Path(disk_path).parts

        if len(parts) >= 2:
            fallback = "/".join(parts[-2:])
            print(
                f"[WARN] Path not under IMAGES_DIR.\n"
                f"       disk_path  = {disk_path}\n"
                f"       IMAGES_DIR = {IMAGES_DIR}\n"
                f"       fallback   = /images/{fallback}"
            )
            return f"/images/{fallback}"

        print(f"[ERROR] Cannot convert path to URL: {disk_path}")
        return ""


def _serialize_figures(figures: list[dict]) -> list[dict]:
    serialized = []
    for fig in figures or []:
        disk_path = fig.get("image_path", "")
        image_url = _disk_path_to_url(disk_path)

        if not image_url:
            continue

        serialized.append({
            "paper":       fig.get("paper_name", ""),
            "page":        fig.get("page", 0),
            "figure_id":   fig.get("figure_id", 0),
            "image_url":   image_url,
            "description": fig.get("description", ""),
            "score":       float(fig.get("score", 0.0)),
        })

    return serialized


def _serialize_tables(tables: list[dict]) -> list[dict]:
    serialized = []
    for table in tables or []:
        serialized.append({
            "paper":    table.get("paper_name", ""),
            "page":     table.get("page", 0),
            "table_id": table.get("table_id", 0),
            "text":     table.get("text", ""),
            "score":    float(table.get("score", 0.0)),
        })

    return serialized


def _serialize_sources(chunks: list[dict]) -> list[str]:
    sources = []
    for chunk in chunks or []:
        sources.append(
            f"{chunk.get('paper_name', 'unknown')} "
            f"(Page {chunk.get('page', '?')})"
        )

    return sources


def ask_question(query: str, top_k: int = 5):
    graph = _get_graph()

    print("\n========== STARTING GRAPH ==========")

    result = graph.invoke({
        "query": query,
        "top_k": top_k,
    })

    print("\n========== GRAPH FINISHED ==========")
    print(result)

    answer = result.get("final_answer") or result.get("answer", "")

    return {
        "answer": answer,
        "figures": _serialize_figures(result.get("retrieved_figures", [])),
        "tables": _serialize_tables(result.get("retrieved_tables", [])),
        "sources": _serialize_sources(result.get("retrieved_text", [])),
    }