# Building Your First Vector Database with ChromaDB

A hands-on introduction to **vector databases and semantic search** using [ChromaDB](https://www.trychroma.com/). This project demonstrates how to transform raw text into vector embeddings, store them locally, and retrieve semantically relevant information using similarity search.

Built entirely for **CPU execution**, the project uses ChromaDB's default ONNX-based embedding model (`all-MiniLM-L6-v2`) and a persistent local database. No GPU, external embedding API, or paid API keys are required.

The goal is to understand the fundamentals of a vector database through a practical, end-to-end implementation — from document ingestion and embedding generation to semantic retrieval, filtering, CRUD operations, and persistence.

## What You'll Learn

- **Vector Embeddings:** Convert text documents into numerical representations that capture semantic meaning.
- **Semantic Search:** Retrieve relevant documents based on meaning rather than exact keyword matches.
- **HNSW Indexing:** Perform efficient approximate nearest-neighbor search using cosine similarity.
- **Metadata Filtering:** Combine vector similarity with structured metadata conditions.
- **Hybrid Retrieval:** Apply document-level text filtering alongside vector search.
- **CRUD Operations:** Insert, retrieve, update, upsert, and delete vector records.
- **Persistent Storage:** Maintain vector collections across application restarts.
- **Retrieval Evaluation:** Compare traditional keyword matching against semantic search.

## How Vector Search Works

```mermaid
flowchart LR
    A["text"] --> B["embedding (all-MiniLM-L6-v2, 384-d)"]
    B --> C["stored vector (ChromaDB)"]
    C --> D["nearest-neighbour search"]
```

### Why Normal Databases Can't Search by Meaning

Traditional SQL/keyword databases compare **exact characters or tokens** (`LIKE '%router%'`, inverted indexes). If a user asks *"my internet keeps disconnecting, how do I fix it?"* and the stored doc says *"Reboot your router and check the Ethernet cable if connectivity drops"*, there are **zero overlapping keywords** — a normal database returns nothing or ranks the wrong doc higher.

A vector database converts both documents and queries into dense numeric vectors (**embeddings**) using a model like `all-MiniLM-L6-v2`. Semantically similar phrases land **close together** in 384-dimensional space, so nearest-neighbour search finds the right answer by **meaning**, even with zero shared words (see `04_persistence_check.py`: **0/5** keyword matches vs **5/5** ChromaDB matches).

## Sheet-Exact In-Memory Demo (`src/sheet_demo.py`)

For an exact walkthrough of the Module 4.3 sheet using the existing [`data/sample_docs.json`](data/sample_docs.json) dataset:

- **In-memory client:** `chromadb.Client()` (`EphemeralClient`) with default `all-MiniLM-L6-v2` embeddings and default `l2` distance space
- **`collection.add(...)`:** loads all 30 docs with `documents`, `ids`, and `metadatas`
- **Query 1 (`n_results=3`):** semantic search with distances printed (`doc_1`: `1.1311`, `doc_4`: `1.1608`, `doc_3`: `1.3096`)
- **Query 2 (`n_results=3`):** metadata-filtered search with `where={"category": "billing"}` (`doc_7`: `0.9386`, `doc_10`: `1.0164`, `doc_11`: `1.0692`)
- **Update & Delete:** `update()` on `doc_1` (`30 → 30`), `delete()` on `doc_30` (`30 → 29`), plus the 4-stage pipeline diagram

```powershell
python src/sheet_demo.py
```

## Architecture

```text
             Sample Documents
            (sample_docs.json)
                    |
                    v
           Document Processing
                    |
                    v
             Text Embeddings
          all-MiniLM-L6-v2
             (384 dimensions)
                    |
                    v
              ChromaDB
           PersistentClient
                    |
             HNSW Index
           Cosine Similarity
                    |
          +---------+----------+
          v         v          v
      Semantic   Metadata    Document
       Search     Filters     Filters
          |         |          |
          +---------+----------+
                    |
                    v
             Relevant Results
```

## Project Structure

```text
.
├── data/
│   └── sample_docs.json
├── chroma_db/                  # Persistent local vector database
├── src/
│   ├── 01_ingest.py            # Document ingestion and embedding storage
│   ├── 02_query.py             # Semantic search and filtering
│   ├── 03_crud_demo.py         # Complete CRUD lifecycle
│   ├── 04_persistence_check.py # Persistence and retrieval evaluation
│   ├── search.py               # Ad-hoc CLI search with Rich table formatting
│   └── sheet_demo.py           # Sheet-exact in-memory demo (add, query, filter, update, delete)
├── notebooks/                  # Optional experimentation workspace
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

The project uses a curated dataset of **30 technical-support documents**, stored in `data/sample_docs.json`.

Each record contains:
- `id`: Unique document identifier.
- `text`: Actual document content.
- `category`: Document category.
- `source`: Origin or document type.
- `year`: Publication year.

The dataset covers five categories:

| Category | Example Content |
|---|---|
| Networking | Router configuration, connectivity issues |
| Billing | Payments, duplicate charges, refunds |
| Account | Authentication, password recovery |
| Hardware | Laptop overheating, device troubleshooting |
| Software | Application crashes, installation issues |

Documents span 2022–2025 and five source types, including FAQs, troubleshooting guides, knowledge-base articles, policy documents, and release notes.

The dataset also includes deliberately constructed paraphrased queries with zero non-stopword keyword overlap with their target documents. This makes it possible to demonstrate where semantic retrieval offers an advantage over basic keyword matching.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.10–3.12 | Core implementation |
| ChromaDB 1.5.9 | Vector database |
| all-MiniLM-L6-v2 | Text embedding generation |
| ONNX Runtime | CPU-based embedding inference |
| HNSW | Approximate nearest-neighbor indexing |
| Cosine Similarity | Vector distance measurement |
| JSON | Sample document storage |

## Getting Started

### 1. Clone the Repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** During the first ingestion, ChromaDB automatically downloads the `all-MiniLM-L6-v2` ONNX embedding model (approximately 79.3 MB). It is cached locally, allowing subsequent embedding and querying operations to run offline without external API calls.

## Running the Project

Execute the scripts sequentially from the project root.

### Step 1: Document Ingestion

```bash
python src/01_ingest.py
```

Initializes a persistent ChromaDB client, creates the collection, generates embeddings, and stores the documents using `upsert()`.

Running the script again verifies idempotency: existing records are updated rather than duplicated.

### Step 2: Semantic Search

```bash
python src/02_query.py
```

Explores four retrieval patterns:

1. Basic semantic similarity search.
2. Paraphrased queries with zero keyword overlap.
3. Metadata filtering using conditions such as category and year.
4. Combined vector search and document filtering using `where_document`.

The results include similarity scores and document metadata.

### Step 3: CRUD Operations

```bash
python src/03_crud_demo.py
```

Demonstrates the complete document lifecycle:

- Read existing documents.
- Update document content and metadata.
- Insert new records using upsert.
- Delete records.
- Restore modified records to their original state.

Document counts are verified after each operation.

### Step 4: Persistence and Retrieval Evaluation

```bash
python src/04_persistence_check.py
```

Reinitializes the database using a fresh client to verify that previously stored documents and embeddings survive application restarts.

It also compares a basic keyword-matching baseline against ChromaDB's semantic retrieval.

## Results and Observations

The following results were obtained from a clean execution of the pipeline.

### 1. Vector Database Ingestion

| Parameter | Result |
|---|---|
| Collection | `knowledge_base` |
| Documents ingested | 30 |
| Embedding dimensions | 384 |
| Distance metric | Cosine |
| Index | HNSW |
| Storage | Persistent local storage |

### 2. Semantic Retrieval

A paraphrased query such as:

> My internet keeps disconnecting, how do I fix it?

Successfully retrieves `doc_1`, even though the query does not share non-stopword keywords with the original document.

This demonstrates how semantic search can retrieve conceptually relevant information despite differences in wording.

### 3. CRUD Verification

| Operation | Document Count |
|---|---:|
| Initial ingestion | 30 |
| After update | 30 |
| After inserting a new document | 31 |
| After deletion | 30 |
| Final restored state | 30 |

### 4. Keyword Search vs. Semantic Search

Five test queries were evaluated against their expected target documents.

| Metric | Keyword Search | ChromaDB |
|---|---:|---:|
| Correct top-1 retrieval | 0/5 | 5/5 |
| Top-1 accuracy | 0% | 100% |

The keyword baseline relies on exact token overlap, whereas ChromaDB compares semantic representations of the query and stored documents.

**Observation:** On this deliberately constructed test set, semantic retrieval successfully identifies all five expected documents. These results demonstrate the intended behavior of the experiment, not a general guarantee of 100% retrieval accuracy.

## Key Concepts Explored

### 1. What is a Vector Database?

Unlike traditional databases that primarily store and retrieve structured records, vector databases store numerical embeddings representing the semantic properties of data.

This makes them useful for similarity-based retrieval, recommendation systems, document search, and retrieval-augmented generation (RAG).

### 2. What are Embeddings?

An embedding model converts text into a numerical vector.

For example:

```text
How do I fix my internet connection?
                |
                v
        Embedding Model
                |
                v
       [0.1067, -0.0749, ...]
                |
                v
          384 Dimensions
```

Texts with similar meanings tend to have nearby vector representations.

### 3. How Does HNSW Work?

HNSW (Hierarchical Navigable Small World) is an approximate nearest-neighbor indexing algorithm.

Instead of comparing a query against every stored vector, it navigates a graph structure to efficiently identify nearby vectors.

This project uses cosine distance as its similarity metric.

### 4. What is Persistence?

A persistent ChromaDB client stores collection data locally, allowing it to be accessed across different Python executions.

```python
client = chromadb.PersistentClient(
    path="./chroma_db"
)
```

This differs from an ephemeral in-memory client, whose data does not survive the end of its lifecycle.

## Common Pitfalls and Lessons

1. **Persistence:** Use `PersistentClient()` instead of an ephemeral client when data must survive restarts.
2. **Distance metric:** Configure the HNSW cosine space when creating the collection. Changing the metric requires recreating the collection.
3. **Consistent embeddings:** Use the same embedding model for document ingestion and query generation.
4. **Idempotent ingestion:** Prefer `upsert()` over `add()` when ingestion scripts may be executed repeatedly.
5. **Metadata updates:** ChromaDB merges metadata during updates. Explicitly handle keys that need to be removed.
6. **CPU-only execution:** ChromaDB's default ONNX embedding function is sufficient for this starter project; a separate GPU-based embedding stack is unnecessary.
7. **Dependency compatibility:** The requirements file pins `tokenizers<1.0` to avoid compatibility issues with ChromaDB's ONNX MiniLM implementation.

## Resetting the Database

To verify the ingestion and persistence pipeline from scratch:

```powershell
if (Test-Path chroma_db) {
    Remove-Item -Recurse -Force chroma_db
}

python src/01_ingest.py
python src/04_persistence_check.py
```

## Future Scope

This project establishes the fundamentals of vector storage and semantic retrieval. Possible extensions include:

- Integrating custom embedding models.
- Building a document ingestion pipeline for PDFs and web content.
- Implementing hybrid search with keyword and vector ranking.
- Exploring metadata-aware retrieval strategies.
- Building a simple Retrieval-Augmented Generation (RAG) application.
- Experimenting with larger datasets and retrieval evaluation metrics.

## Conclusion

This project provides a practical foundation for understanding vector databases without the complexity of cloud infrastructure, GPUs, or paid embedding services.

By implementing ingestion, embedding generation, similarity search, filtering, CRUD operations, and persistence from scratch, it demonstrates the complete lifecycle of a local vector database using ChromaDB.

**The central takeaway:** Traditional keyword search looks for matching words; vector search looks for matching meaning.