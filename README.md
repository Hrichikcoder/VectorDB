# Module 4.3 — Your First Vector Database with ChromaDB

A lightweight, **CPU-only** starter project demonstrating local vector storage, HNSW cosine similarity search, metadata/document filtering, full CRUD lifecycle, persistence verification, and a keyword-vs-semantic comparison using **ChromaDB 1.x** — with no GPU or paid API keys required.

## Architecture

```text
data/sample_docs.json (30 curated tech-support docs)
        │
        ▼
ChromaDB default ONNX embedding function (all-MiniLM-L6-v2, 384-dim, CPU)
        │
        ▼
PersistentClient (./chroma_db, HNSW index, cosine space)
        │
        ├── src/01_ingest.py            → Idempotent upsert() + count()/peek()
        ├── src/02_query.py             → Semantic, paraphrase, where, where_document
        ├── src/03_crud_demo.py         → Read, update, upsert, delete (+ clean restore)
        └── src/04_persistence_check.py → Cold-reload assertions + keyword vs. semantic table
```

## Project Structure

```text
.
├── data/
│   └── sample_docs.json        # 30 tech-support docs (id, text, category, source, year)
├── chroma_db/                  # Local persisted ChromaDB index (gitignored)
├── src/
│   ├── 01_ingest.py            # Initialize PersistentClient, create collection, upsert docs
│   ├── 02_query.py             # 4 progressive query patterns + cosine similarity scores
│   ├── 03_crud_demo.py         # Full CRUD lifecycle with count() after each mutation
│   └── 04_persistence_check.py # Cold-reload verification + naive keyword baseline
├── notebooks/                  # Optional workspace for walkthrough notebook
├── .gitignore
├── requirements.txt            # Pinned CPU-only environment (chromadb==1.5.9, tokenizers<1.0)
└── README.md
```

## Dataset

[`data/sample_docs.json`](data/sample_docs.json) contains **30 curated tech-support records** across 5 balanced categories (`networking`, `billing`, `account`, `hardware`, `software`), spanning `2022–2025` (`year`) and 5 sources (`kb_article`, `troubleshooting_guide`, `faq`, `policy_doc`, `release_notes`).

- Four documents (`doc_1`, `doc_2`, `doc_4`, `doc_6`) contain `"router"` for hybrid `where_document` demos.
- Five queries deliberately share **zero non-stopword keywords** with their target documents (`doc_1`, `doc_7`, `doc_13`, `doc_19`, `doc_25`).

## Setup (Windows PowerShell)

Python **3.10–3.12** is recommended for smooth CPU wheel support (verified on **Python 3.11.9**).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** On the very first document ingestion, ChromaDB downloads the `all-MiniLM-L6-v2` ONNX model (~79.3 MB) into your local cache (`~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/`). After that, all ingestion and querying run offline on CPU with zero API keys.

## Running the Pipeline

Run the full workflow from the project root:

```powershell
python src/01_ingest.py
python src/01_ingest.py            # Second run verifies idempotent upsert (count stays 30)
python src/02_query.py
python src/03_crud_demo.py
python src/04_persistence_check.py
```

To verify cleanly from scratch, delete `chroma_db/` first:

```powershell
if (Test-Path chroma_db) { Remove-Item -Recurse -Force chroma_db }
python src/01_ingest.py
python src/04_persistence_check.py
```

## Sample Outputs (Verified Clean Run)

### 1. Ingestion (`01_ingest.py`)

```text
Database path   : D:\VectorDB\chroma_db
Collection      : knowledge_base
Collection meta : {'description': 'Module 4.3 starter vector database'}
Total documents : 30

--- Peek (limit=1) ---
ID              : doc_1
Metadata        : {'source': 'troubleshooting_guide', 'year': 2025, 'category': 'networking'}
Document        : Reboot your router and check the Ethernet cable if connectivity drops.
Embedding dims  : 384
Vector preview  : [0.1067, -0.0749, 0.0626, -0.0063, 0.012, 0.0187, -0.1438, -0.076] ...
```

Re-running `01_ingest.py` keeps `Total documents : 30` with no duplicate-ID errors.

### 2. Query Patterns (`02_query.py`)

- **Basic semantic** (`"how to export dashboard data"`): `#1 doc_30` (`dist=0.3907`, `sim=0.6093`)
- **Paraphrase, 0 keyword overlap** (`"my internet keeps disconnecting, how do I fix it?"`): `#1 doc_1` (`dist=0.5656`, `sim=0.4344`)
- **Metadata filter** (`category='networking' AND year >= 2024`): returns `doc_1` (2025), `doc_4` (2025), `doc_3` (2024) — excludes 2022/2023 docs
- **Hybrid vector + full-text filter** (`where_document={"$contains": "router"}`): returns `doc_2`, `doc_6`, `doc_4`

### 3. CRUD Lifecycle (`03_crud_demo.py`)

```text
Initial count: 30
Matched 6 billing docs: ['doc_7', 'doc_8', 'doc_9', 'doc_10', 'doc_11', 'doc_12']
Count after update : 30   (doc_1 text & metadata updated)
Count after upsert : 31   (doc_new inserted)
Count after delete : 30   (doc_new removed; lookup returns [])
Restored doc_1 meta : {'category': 'networking', 'year': 2025, 'source': 'troubleshooting_guide'}
Final count         : 30
```

### 4. Cold-Reload & Keyword Baseline (`04_persistence_check.py`)

| Expected | Keyword Top-1 | Chroma Top-1 (sim) | Shared | Query |
| --- | --- | --- | --- | --- |
| `doc_1` | `doc_1 (hits=0)` | `doc_1 (0.4344)` | 0 | `my internet keeps disconnecting, how do I f...` |
| `doc_7` | `doc_10 (hits=1)` | `doc_7 (0.5307)` | 0 | `I got billed twice on my credit card, when ...` |
| `doc_13` | `doc_11 (hits=1)` | `doc_13 (0.4039)` | 0 | `how do I turn on two-factor login protection?` |
| `doc_19` | `doc_1 (hits=0)` | `doc_19 (0.3616)` | 0 | `my laptop feels super hot and the fan is loud` |
| `doc_25` | `doc_26 (hits=2)` | `doc_25 (0.5148)` | 0 | `the application freezes and crashes wheneve...` |

`Summary -> Keyword matched (hits>0): 0/5 | ChromaDB matched #1: 5/5`

## Common Pitfalls

1. **Forgetting persistence:** `chromadb.Client()` creates an in-memory `EphemeralClient` whose data vanishes on exit. Always use `chromadb.PersistentClient(path=...)` when data must survive across processes.
2. **Wrong `space` syntax / late changes:** Use `configuration={"hnsw": {"space": "cosine"}}` at collection creation time (preferred over legacy `metadata={"hnsw:space": "cosine"}`). The HNSW metric (`cosine`, `l2`, or `ip`) **cannot be changed** after creation — create a new collection or delete and recreate it instead.
3. **Mixing embedding models:** Querying a collection with a different embedding model than the one used for ingestion breaks similarity scores (or raises a dimension mismatch error). Always keep ingestion and query embedding functions identical.
4. **Duplicate IDs on re-run:** Prefer `collection.upsert()` over `collection.add()` in ingestion scripts so re-runs stay idempotent.
5. **Metadata merging on `update()`:** ChromaDB's `update()` **merges** metadata dicts rather than replacing them. To remove a metadata key (as `03_crud_demo.py` does when restoring `doc_1`), explicitly pass `"key": None`.
6. **Installing heavy GPU stacks unnecessarily:** Keep the environment minimal with `chromadb` (CPU ONNX Runtime default) unless you specifically want to demo `sentence-transformers`.
7. **`chromadb==1.5.9` + `tokenizers==1.0.0` incompatibility:** `chromadb==1.5.9` leaves `tokenizers>=0.13.2` uncapped, and `tokenizers==1.0.0` removed `Tokenizer.enable_truncation` used by `ONNXMiniLM_L6_V2`. This repo pins `tokenizers<1.0` (`0.23.3`) in [`requirements.txt`](requirements.txt).
