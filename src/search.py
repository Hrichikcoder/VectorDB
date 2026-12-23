"""
Usage examples:
  python src/search.py "my screen stays blank when I plug in a second display"
  python src/search.py "connection troubleshooting" -k 5 --category networking --min-year 2024
  python src/search.py "wireless stability" --contains router
"""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "knowledge_base"


def build_where(category: str | None, min_year: int | None) -> dict | None:
    clauses = []
    if category:
        clauses.append({"category": category})
    if min_year is not None:
        clauses.append({"year": {"$gte": min_year}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search the local ChromaDB knowledge_base with clean table output."
    )
    parser.add_argument("query", help="Natural-language search query")
    parser.add_argument("-k", "--n-results", type=int, default=3, help="Number of results")
    parser.add_argument("--category", help="Filter by metadata category")
    parser.add_argument("--min-year", type=int, help="Filter by metadata year >= value")
    parser.add_argument("--contains", help="Require substring in document text")
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    where = build_where(args.category, args.min_year)
    where_document = {"$contains": args.contains} if args.contains else None

    results = collection.query(
        query_texts=[args.query],
        n_results=args.n_results,
        where=where,
        where_document=where_document,
    )

    console = Console(width=105)
    filters = []
    if args.category:
        filters.append(f"category={args.category}")
    if args.min_year is not None:
        filters.append(f"year>={args.min_year}")
    if args.contains:
        filters.append(f"contains='{args.contains}'")
    filter_text = " | ".join(filters) if filters else "none"

    console.print(
        Panel(
            f"[bold cyan]Query:[/bold cyan] {args.query}\n"
            f"[dim]Collection: {COLLECTION_NAME} ({collection.count()} docs)  •  "
            f"Space: cosine  •  Top-K: {args.n_results}  •  Filters: {filter_text}[/dim]",
            border_style="bright_blue",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    ids = results["ids"][0]
    if not ids:
        console.print("[yellow]No matching documents found.[/yellow]")
        return

    table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold white on dark_blue",
        expand=True,
    )
    table.add_column("#", justify="right", width=3, style="bold")
    table.add_column("ID", width=8, style="cyan", no_wrap=True)
    table.add_column("Sim", justify="right", width=7, style="green", no_wrap=True)
    table.add_column("Dist", justify="right", width=7, style="dim", no_wrap=True)
    table.add_column("Category", width=11, style="magenta", no_wrap=True)
    table.add_column("Year", justify="right", width=6, style="yellow", no_wrap=True)
    table.add_column("Document", ratio=1)

    for rank, (doc_id, dist, meta, doc) in enumerate(
        zip(
            ids,
            results["distances"][0],
            results["metadatas"][0],
            results["documents"][0],
        ),
        start=1,
    ):
        sim = 1.0 - dist
        sim_color = "bright_green" if sim >= 0.4 else ("yellow" if sim >= 0.25 else "red")
        table.add_row(
            str(rank),
            doc_id,
            f"[{sim_color}]{sim:.3f}[/{sim_color}]",
            f"{dist:.3f}",
            str(meta.get("category", "")),
            str(meta.get("year", "")),
            doc,
        )

    console.print(table)


if __name__ == "__main__":
    main()
