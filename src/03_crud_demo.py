"""Phase 4B: Demonstrate the ChromaDB CRUD lifecycle.

Operations covered (printing collection.count() after each mutation):
- Read   : get() by ID and by metadata filter
- Update : update() an existing document and its metadata
- Upsert : upsert() a new document (insert path)
- Delete : delete() the temporary document

Restores doc_1 to its original text/metadata at the end so downstream scripts
and cold-reload checks always see the canonical sample dataset.
"""

from __future__ import annotations

from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_base"


def main() -> None:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    print(f"Initial count: {collection.count()}")

    # --- READ (by ID) ---
    print("\n=== 1. READ (by ID: doc_1) ===")
    original = collection.get(ids=["doc_1"])
    original_doc = original["documents"][0]
    original_meta = original["metadatas"][0]
    print(f"doc_1 metadata : {original_meta}")
    print(f"doc_1 document : {original_doc}")

    # --- READ (by metadata filter) ---
    print("\n=== 1b. READ (where category='billing') ===")
    billing = collection.get(where={"category": "billing"})
    print(f"Matched {len(billing['ids'])} billing docs: {billing['ids']}")

    # --- UPDATE ---
    print("\n=== 2. UPDATE (doc_1) ===")
    updated_doc = (
        "Power-cycle your router for 30 seconds and reseat the Ethernet cable "
        "if connectivity drops."
    )
    updated_meta = {**original_meta, "updated": True}
    collection.update(
        ids=["doc_1"],
        documents=[updated_doc],
        metadatas=[updated_meta],
    )
    after_update = collection.get(ids=["doc_1"])
    print(f"Updated doc_1 meta : {after_update['metadatas'][0]}")
    print(f"Updated doc_1 text : {after_update['documents'][0]}")
    print(f"Count after update : {collection.count()}")

    # --- UPSERT (new record) ---
    print("\n=== 3. UPSERT (doc_new) ===")
    collection.upsert(
        ids=["doc_new"],
        documents=[
            "Temporary diagnostic article: test ping latency to 8.8.8.8 to isolate packet loss."
        ],
        metadatas=[
            {
                "category": "networking",
                "source": "troubleshooting_guide",
                "year": 2025,
            }
        ],
    )
    after_upsert = collection.get(ids=["doc_new"])
    print(f"Upserted doc_new   : {after_upsert['ids']} -> {after_upsert['documents'][0]}")
    print(f"Count after upsert : {collection.count()}")

    # --- DELETE ---
    print("\n=== 4. DELETE (doc_new) ===")
    collection.delete(ids=["doc_new"])
    after_delete = collection.get(ids=["doc_new"])
    print(f"doc_new lookup     : {after_delete['ids']} (empty = deleted)")
    print(f"Count after delete : {collection.count()}")

    # Restore doc_1 so the persisted collection matches data/sample_docs.json.
    # ChromaDB update() merges metadata dicts, so explicitly remove "updated".
    collection.update(
        ids=["doc_1"],
        documents=[original_doc],
        metadatas=[{**original_meta, "updated": None}],
    )
    restored = collection.get(ids=["doc_1"])
    print(f"\nRestored doc_1 meta : {restored['metadatas'][0]}")
    print(f"Final count         : {collection.count()}")


if __name__ == "__main__":
    main()
