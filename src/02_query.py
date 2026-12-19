"""Phase 4A: Demonstrate four progressive ChromaDB query patterns.

Patterns covered:
1. Basic semantic similarity search (with distance & cosine similarity)
2. Paraphrase / synonym search (zero overlapping keywords)
3. Compound metadata filtering with `where` ($and + $gte)
4. Hybrid semantic + full-text filtering with `where_document` ($contains)
"""

from __future__ import annotations

from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_base"


def print_results(title: str, query_text: str, results: dict) -> None:
    """Pretty-print ChromaDB query results."""
    print(f"\n=== {title} ===")
    print(f'Query: "{query_text}"')

    ids = results["ids"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    documents = results["documents"][0]

    if not ids:
        print("  (no matching documents)")
        return

    for rank, (doc_id, dist, meta, doc) in enumerate(
        zip(ids, distances, metadatas, documents), start=1
    ):
        similarity = 1.0 - dist  # cosine space: similarity = 1 - distance
        print(
            f"  #{rank} | id={doc_id} | dist={dist:.4f} | sim={similarity:.4f} | meta={meta}"
        )
        print(f"      {doc}")


def main() -> None:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    print(f"Loaded '{COLLECTION_NAME}' with {collection.count()} documents.")

    # 1. Basic semantic query
    q1 = "how to export dashboard data"
    r1 = collection.query(query_texts=[q1], n_results=3)
    print_results("1. Basic Semantic Query", q1, r1)

    # 2. Paraphrase / synonym query (zero overlapping keywords with target doc_1)
    q2 = "my internet keeps disconnecting, how do I fix it?"
    r2 = collection.query(query_texts=[q2], n_results=3)
    print_results("2. Paraphrase Query (Zero Keyword Overlap -> doc_1)", q2, r2)

    # 3. Compound metadata filter (where)
    q3 = "connection troubleshooting"
    r3 = collection.query(
        query_texts=[q3],
        n_results=3,
        where={"$and": [{"category": "networking"}, {"year": {"$gte": 2024}}]},
    )
    print_results(
        "3. Metadata Filter (category='networking' AND year >= 2024)", q3, r3
    )

    # 4. Hybrid full-text + vector filter (where_document)
    q4 = "wireless security and stability"
    r4 = collection.query(
        query_texts=[q4],
        n_results=3,
        where_document={"$contains": "router"},
    )
    print_results(
        "4. Hybrid Vector + Full-Text Filter (contains 'router')", q4, r4
    )


if __name__ == "__main__":
    main()
