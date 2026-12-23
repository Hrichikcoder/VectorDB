"""Exact walkthrough matching the Module 4.3 sheet using the existing dataset.

Sheet steps covered:
1. Create an in-memory ChromaDB client and a collection (default all-MiniLM-L6-v2)
2. Add documents with collection.add(documents=..., ids=..., metadatas=...)
3. Query 1: collection.query(query_texts=[...], n_results=3) with distances
4. Query 2: Filtered query with where={"category": "billing"} and distances
5. Update one entry, delete one entry, and show count() before and after
6. Print the pipeline diagram: text -> embedding -> stored vector -> nearest-neighbour search
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_docs.json"
COLLECTION_NAME = "knowledge_base"


def render_results(
    console: Console,
    title: str,
    query_text: str,
    results: dict,
    filter_label: str = "none",
) -> None:
    """Display top-K query hits with distances in a clean, screenshot-ready table."""
    console.print(
        Panel(
            f"[bold cyan]{title}[/bold cyan]\n"
            f"[white]Query:[/white] \"{query_text}\"   "
            f"[dim]|  Filter: {filter_label}  |  n_results: 3[/dim]",
            border_style="bright_blue",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold white on dark_blue",
        expand=True,
    )
    table.add_column("#", justify="right", width=3, style="bold")
    table.add_column("ID", width=8, style="cyan", no_wrap=True)
    table.add_column("Distance", justify="right", width=9, style="green", no_wrap=True)
    table.add_column("Category", width=11, style="magenta", no_wrap=True)
    table.add_column("Year", justify="right", width=6, style="yellow", no_wrap=True)
    table.add_column("Document", ratio=1)

    for rank, (doc_id, dist, meta, doc) in enumerate(
        zip(
            results["ids"][0],
            results["distances"][0],
            results["metadatas"][0],
            results["documents"][0],
        ),
        start=1,
    ):
        table.add_row(
            str(rank),
            doc_id,
            f"{dist:.4f}",
            str(meta.get("category", "")),
            str(meta.get("year", "")),
            doc,
        )

    console.print(table)


def main() -> None:
    console = Console(width=105)

    # Pipeline diagram required by the sheet
    console.print(
        Panel(
            "[bold]text[/bold]  ──►  "
            "[bold cyan]embedding (all-MiniLM-L6-v2, 384-d)[/bold cyan]  ──►  "
            "[bold magenta]stored vector[/bold magenta]  ──►  "
            "[bold green]nearest-neighbour search[/bold green]",
            title="[bold white]How Vector Search Works[/bold white]",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )

    # 1. Create an in-memory client and a collection
    # chromadb.Client() creates an in-memory EphemeralClient (data resets on exit).
    # Default embedding function is Chroma's built-in all-MiniLM-L6-v2 (ONNX, CPU).
    client = chromadb.Client()
    collection = client.create_collection(name=COLLECTION_NAME)

    # Load existing curated dataset from data/sample_docs.json
    with DATA_PATH.open("r", encoding="utf-8") as f:
        docs = json.load(f)

    # 2. Add documents with collection.add(...)
    collection.add(
        documents=[d["text"] for d in docs],
        ids=[d["id"] for d in docs],
        metadatas=[
            {"category": d["category"], "source": d["source"], "year": d["year"]}
            for d in docs
        ],
    )
    space = collection.configuration_json.get("hnsw", {}).get("space", "default (l2)")
    console.print(
        f"[bold]Client:[/bold] in-memory  |  "
        f"[bold]Collection:[/bold] {collection.name}  |  "
        f"[bold]Space:[/bold] {space}  |  "
        f"[bold]Count after add():[/bold] [green]{collection.count()}[/green]\n"
    )

    # 3. Query 1: semantic search (top-3 with distances, zero shared keywords with doc_1)
    q1 = "my internet keeps disconnecting, how do I fix it?"
    r1 = collection.query(query_texts=[q1], n_results=3)
    render_results(console, "Query 1 — Semantic Search", q1, r1)

    # 4. Query 2: filtered search (where category = 'billing')
    q2 = "I got billed twice on my credit card, when do I get my money back?"
    r2 = collection.query(
        query_texts=[q2],
        n_results=3,
        where={"category": "billing"},
    )
    render_results(
        console,
        "Query 2 — Filtered Metadata Search",
        q2,
        r2,
        filter_label="where={'category': 'billing'}",
    )

    # 5. Update one entry and delete one entry, showing count() before and after
    count_before_update = collection.count()
    new_text = (
        "Power-cycle your router for 30 seconds and reseat the Ethernet cable "
        "if connectivity drops."
    )
    collection.update(
        ids=["doc_1"],
        documents=[new_text],
        metadatas=[{"category": "networking", "source": "troubleshooting_guide", "year": 2025}],
    )
    count_after_update = collection.count()
    updated = collection.get(ids=["doc_1"])

    count_before_delete = collection.count()
    collection.delete(ids=["doc_30"])
    count_after_delete = collection.count()
    deleted_lookup = collection.get(ids=["doc_30"])["ids"]

    summary = Table(
        title="Update & Delete — Collection Count Check",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold white on dark_blue",
        expand=True,
    )
    summary.add_column("Operation", width=18, style="cyan", no_wrap=True)
    summary.add_column("Target ID", width=10, style="magenta", no_wrap=True)
    summary.add_column("Count Before", justify="right", width=13)
    summary.add_column("Count After", justify="right", width=12, style="bold green")
    summary.add_column("Verification", ratio=1)

    summary.add_row(
        "update()",
        "doc_1",
        str(count_before_update),
        str(count_after_update),
        f"New text: {updated['documents'][0]}",
    )
    summary.add_row(
        "delete()",
        "doc_30",
        str(count_before_delete),
        str(count_after_delete),
        f"Lookup doc_30 -> {deleted_lookup} (empty = deleted)",
    )
    console.print(summary)


if __name__ == "__main__":
    main()
