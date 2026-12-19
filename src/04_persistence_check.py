"""Phase 5: Cold-reload persistence check + naive keyword baseline comparison.

Run this script in a fresh Python process after 01_ingest.py to verify that:
1. PersistentClient reloads `knowledge_base` from ./chroma_db with no re-ingest.
2. Document count and canonical metadata match data/sample_docs.json.
3. Semantic search outperforms a naive word-overlap baseline on 5 paraphrase
   queries (zero overlapping keywords with the target document).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_docs.json"
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_base"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "do",
    "for",
    "get",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "the",
    "to",
    "when",
}

TEST_QUERIES: list[tuple[str, str]] = [
    ("doc_1", "my internet keeps disconnecting, how do I fix it?"),
    ("doc_7", "I got billed twice on my credit card, when do I get my money back?"),
    ("doc_13", "how do I turn on two-factor login protection?"),
    ("doc_19", "my laptop feels super hot and the fan is loud"),
    ("doc_25", "the application freezes and crashes whenever I launch it"),
]


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric word tokens excluding basic stopwords."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def keyword_top1(query: str, docs: list[dict]) -> tuple[str, int]:
    """Return the document ID with the highest non-stopword overlap."""
    q_tokens = tokenize(query)
    best_doc = max(docs, key=lambda d: len(q_tokens & tokenize(d["text"])))
    best_hits = len(q_tokens & tokenize(best_doc["text"]))
    return best_doc["id"], best_hits


def main() -> None:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        expected_docs = json.load(f)

    # Fresh PersistentClient connection — no add() or upsert() calls!
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    actual_count = collection.count()
    expected_count = len(expected_docs)
    print(f"Cold-reloaded '{COLLECTION_NAME}' from {DB_DIR}")
    print(f"Document count: {actual_count} (expected {expected_count})")
    assert actual_count == expected_count, (
        f"Count mismatch: got {actual_count}, expected {expected_count}"
    )

    # Spot-check canonical metadata for doc_1
    doc1 = collection.get(ids=["doc_1"])
    expected_doc1 = next(d for d in expected_docs if d["id"] == "doc_1")
    assert doc1["documents"][0] == expected_doc1["text"], "doc_1 text mismatch"
    assert doc1["metadatas"][0] == {
        "category": expected_doc1["category"],
        "source": expected_doc1["source"],
        "year": expected_doc1["year"],
    }, f"doc_1 metadata mismatch: {doc1['metadatas'][0]}"
    print("Assertion passed: count and doc_1 match sample_docs.json.")

    # Optional extension: Naive keyword baseline vs. ChromaDB semantic search
    print("\n=== Naive Keyword Overlap vs. ChromaDB Semantic Search (5 Paraphrase Queries) ===")
    header = (
        f"{'Expected':<8} | {'Keyword Top-1':<18} | {'Chroma Top-1 (sim)':<20} | "
        f"{'Shared':<6} | Query"
    )
    print(header)
    print("-" * len(header) + "-" * 30)

    kw_correct = 0
    chroma_correct = 0

    for expected_id, query in TEST_QUERIES:
        target_text = next(d["text"] for d in expected_docs if d["id"] == expected_id)
        shared_count = len(tokenize(query) & tokenize(target_text))

        kw_id, kw_hits = keyword_top1(query, expected_docs)
        kw_label = f"{kw_id} (hits={kw_hits})"
        if kw_id == expected_id and kw_hits > 0:
            kw_correct += 1

        res = collection.query(query_texts=[query], n_results=1)
        ch_id = res["ids"][0][0]
        ch_sim = 1.0 - res["distances"][0][0]
        ch_label = f"{ch_id} ({ch_sim:.4f})"
        assert ch_id == expected_id, (
            f"Semantic query missed {expected_id}: got {ch_id} for {query!r}"
        )
        chroma_correct += 1

        short_q = query if len(query) <= 46 else query[:43] + "..."
        print(
            f"{expected_id:<8} | {kw_label:<18} | {ch_label:<20} | "
            f"{shared_count:<6} | {short_q}"
        )

    print(
        f"\nSummary -> Keyword matched (hits>0): {kw_correct}/{len(TEST_QUERIES)} | "
        f"ChromaDB matched #1: {chroma_correct}/{len(TEST_QUERIES)}"
    )
    print("All persistence checks passed!")


if __name__ == "__main__":
    main()
