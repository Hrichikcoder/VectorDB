"""Phase 3: Initialize ChromaDB, create a cosine HNSW collection, and ingest docs.

Uses the modern ChromaDB 1.x API with PersistentClient so vectors and metadata
are saved to disk under ./chroma_db and survive across Python processes.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_docs.json"
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_base"


def load_documents(path: Path) -> list[dict]:
    """Load curated JSON documents from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    docs = load_documents(DATA_PATH)

    # Note: chromadb.EphemeralClient() stores everything in RAM only and loses
    # data on process exit. Use PersistentClient for local disk persistence.
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Note: The HNSW distance metric ("cosine", "l2", or "ip") is immutable
    # after collection creation. To switch metrics later, create a new
    # collection or delete and recreate this one.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"description": "Module 4.3 starter vector database"},
    )

    ids = [doc["id"] for doc in docs]
    documents = [doc["text"] for doc in docs]
    metadatas = [
        {
            "category": doc["category"],
            "source": doc["source"],
            "year": doc["year"],
        }
        for doc in docs
    ]

    # upsert() is idempotent: re-running updates matching IDs instead of
    # raising duplicate-ID errors.
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    print(f"Database path   : {DB_DIR}")
    print(f"Collection      : {collection.name}")
    print(f"Collection meta : {collection.metadata}")
    print(f"Total documents : {collection.count()}")

    sample = collection.peek(limit=1)
    sample_id = sample["ids"][0]
    sample_doc = sample["documents"][0]
    sample_meta = sample["metadatas"][0]
    sample_emb = sample["embeddings"][0]
    preview = [round(float(x), 4) for x in sample_emb[:8]]

    print("\n--- Peek (limit=1) ---")
    print(f"ID              : {sample_id}")
    print(f"Metadata        : {sample_meta}")
    print(f"Document        : {sample_doc}")
    print(f"Embedding dims  : {len(sample_emb)}")
    print(f"Vector preview  : {preview} ...")


if __name__ == "__main__":
    main()
