import sys
import os
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.vectorstore.pinecone_store import PineconeStore


def main():
    """
    Cleanup script: Remove ONLY the legacy __default__ namespace.

    WHY this exists:
    - Old vectors from pre-namespace days are stuck in __default__
    - They're not useful but consume Pinecone quota
    - We need to remove them WITHOUT touching new namespaces

    SAFETY:
    - This ONLY targets __default__ namespace
    - Your text_chunks, figures, tables stay safe
    """

    store = PineconeStore()

    print("\n" + "="*50)
    print("BEFORE CLEANUP")
    print("="*50)
    store.get_stats()

    print("\n[..] Deleting __default__ namespace only...")

    try:
        # Pinecone treats namespace="" as the default namespace
        # This is where vectors go when no namespace is specified
        store.index.delete(delete_all=True, namespace="")
        print("[OK] Default namespace cleared")

    except Exception as e:
        print(f"[WARN] Default namespace: {e}")

    try:
        # Some Pinecone versions also use "__default__" explicitly
        store.index.delete(
            delete_all=True,
            namespace="__default__"
        )
        print("[OK] __default__ namespace cleared")

    except Exception as e:
        print(f"[WARN] __default__: {e}")

    print("\n[..] Waiting 10s for Pinecone to sync...")
    time.sleep(10)

    print("\n" + "="*50)
    print("AFTER CLEANUP")
    print("="*50)
    store.get_stats()

    print("\n[DONE] Cleanup complete!")


if __name__ == "__main__":
    main()