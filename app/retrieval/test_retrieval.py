# test_retriever.py

import sys
import os

# Ensure the root path is appended to path for modular imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.retrieval.retriever import Retriever


def print_results(results):
    """Utility function to print results cleanly without breaking consoles"""
    if not results:
        print("   [INFO] No matching vectors found above threshold.")
        return

    for i, result in enumerate(results, start=1):
        # Format the text preview into a single line
        text_preview = result["text"].replace("\n", " ").strip()
        
        print(f"  {i}. Paper: '{result['paper_name']}'")
        print(f"     Score: {result['score']:.4f}")
        print(f"     Type:  {result['type']}")
        print(f"     Index: Chunk {result['chunk_index']}")
        print(f"     Text:  {text_preview[:150]}...")
        print("-" * 60)


def main():
    print("=== STARTING MULTIMODAL RETRIEVAL DIAGNOSTICS ===")
    retriever = Retriever()

    # ──────────────────────────────────────────────────────────
    # TEST 1: Cross-Paper Text Retrieval
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TEST 1: Cross-paper Semantic Search")
    print("="*60)
    print("Goal: Retrieve matching context from ANY of the 5 papers.")
    
    query1 = "What is the Transformer encoder and decoder architecture?"
    results1 = retriever.retrieve(query=query1, top_k=3, namespace="text_chunks")
    print_results(results1)

    # ──────────────────────────────────────────────────────────
    # TEST 2: Filtered Search (Targeted search on LLaMA only)
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TEST 2: Filtered Paper Search (llama only)")
    print("="*60)
    print("Goal: Force Pinecone to look ONLY inside LLaMA paper chunks.")
    
    query2 = "What are the tokenization details and vocabulary size?"
    results2 = retriever.retrieve(
        query=query2, 
        top_k=2, 
        namespace="text_chunks", 
        paper_filter="llama"
    )
    print_results(results2)

    # ──────────────────────────────────────────────────────────
    # TEST 3: Structured Table Retrieval
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("TEST 3: Table Namespace Search")
    print("="*60)
    print("Goal: Query only table layouts to find performance stats.")
    
    query3 = "BLEU scores comparison benchmarks and evaluation metrics"
    results3 = retriever.retrieve(query=query3, top_k=2, namespace="tables")
    print_results(results3)


if __name__ == "__main__":
    main()