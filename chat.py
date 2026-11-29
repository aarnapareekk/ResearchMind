import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from app.retrieval.retriever import Retriever
from app.llm.generator import Generator
from utils.display import DisplayManager


def load_components():
    print("\n[..] Loading ResearchMind...\n")

    retriever = Retriever()
    generator = Generator()
    display   = DisplayManager()

    print("\n[OK] Ready! Ask questions about your papers.")
    print("     Type 'help' for commands. Type 'quit' to exit.\n")

    return retriever, generator, display


def handle_query(
    query:        str,
    retriever:    Retriever,
    generator:    Generator,
    display:      DisplayManager,
    paper_filter: str = None,
    top_k:        int = 5
) -> list:
    print("\n" + "=" * 60)
    print("  MULTIMODAL RETRIEVAL")
    print("=" * 60)

    # ── Step 1: Retrieve ──────────────────────────────────────────
    # THIS WAS MISSING — results was never defined
    results = retriever.retrieve(
        query=query,
        top_k=top_k,
        paper_filter=paper_filter,
    )

    text_matches   = results.get("text_chunks", [])
    figure_matches = results.get("figures",     [])
    table_matches  = results.get("tables",      [])

    # ── Step 2: Retrieval summary ─────────────────────────────────
    display.show_retrieval_summary(
        text_count=len(text_matches),
        figure_count=len(figure_matches),
        table_count=len(table_matches),
    )

    # ── Step 3: Show figures ──────────────────────────────────────
    shown_figures = display.show_figures(figure_matches)

    # ── Step 4: Show tables ───────────────────────────────────────
    display.show_tables(table_matches)

    # ── Step 5: Format context ────────────────────────────────────
    context = retriever.format_context(results)

    # ── Step 6: Generate answer ───────────────────────────────────
    print("[..] Generating answer...\n")
    try:
        answer = generator.generate(query=query, context=context)
    except Exception as e:
        answer = f"[ERROR] Generator failed: {e}"

    # ── Step 7: Show answer + sources ─────────────────────────────
    display.show_answer(answer)
    display.show_sources(results)

    return shown_figures if shown_figures is not None else []


def print_help():
    print("""
┌──────────────────────────────────────────────────┐
│              ResearchMind Commands               │
├──────────────────────────────────────────────────┤
│  <question>          Ask anything                │
│  show <number>       Open a retrieved figure     │
│                      Example: show 1             │
│  papers              List ingested papers        │
│  stats               Show Pinecone stats         │
│  filter <name>       Restrict to one paper       │
│                      Example: filter attention   │
│  clear filter        Search all papers           │
│  help                Show this menu              │
│  quit                Exit                        │
└──────────────────────────────────────────────────┘
""")


def main():
    retriever, generator, display = load_components()

    paper_filter        = None
    last_figure_matches = []

    print_help()

    while True:
        try:
            prompt = f"[YOU | {paper_filter}] " if paper_filter else "[YOU] "
            query  = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[BYE] Goodbye!\n")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit", "q", "bye"}:
            print("[BYE] Goodbye!\n")
            break

        if query.lower() == "help":
            print_help()
            continue

        if query.lower().startswith("show "):
            try:
                fig_index = int(query.split()[1])
                display.open_figure_by_index(last_figure_matches, fig_index)
            except (ValueError, IndexError):
                print("  [WARN] Usage: show <number>  Example: show 1\n")
            continue

        if query.lower() == "papers":
            papers = retriever.store.list_ingested_papers()
            if papers:
                print("\n  Ingested Papers:")
                for p in papers:
                    print(f"    - {p}")
                print()
            else:
                print("\n  [INFO] No papers ingested yet.\n")
            continue

        if query.lower() == "stats":
            retriever.store.get_stats()
            continue

        if query.lower().startswith("filter "):
            paper_filter = query[7:].strip()
            if paper_filter:
                print(f"\n  [OK] Filtering to: '{paper_filter}'\n")
            else:
                print("\n  [WARN] No paper name given. Example: filter attention\n")
            continue

        if query.lower() in {"clear filter", "clearfilter", "all"}:
            paper_filter = None
            print("\n  [OK] Filter cleared — searching all papers.\n")
            continue

        try:
            last_figure_matches = handle_query(
                query=query,
                retriever=retriever,
                generator=generator,
                display=display,
                paper_filter=paper_filter,
                top_k=5,
            )
        except KeyboardInterrupt:
            print("\n  [INFO] Query interrupted.\n")
            continue
        except Exception as e:
            print(f"\n  [ERROR] {e}\n")
            continue


if __name__ == "__main__":
    main()