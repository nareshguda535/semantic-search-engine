# Semantic Search Engine — Embedding Search with FAISS + FastAPI

Search a document corpus by *meaning*, not keywords: documents and queries
are embedded into vectors, indexed, and ranked by cosine similarity. Ships
with a 10-document data-engineering corpus, a FastAPI service, and a demo
that measures retrieval quality with **precision@k** against labeled
relevant documents.

## What it demonstrates

- The embedding retrieval pipeline: load → embed → index → cosine ranking,
  with scores returned for every hit so ranking is inspectable
- A FAISS `IndexFlatIP` index over L2-normalised vectors (inner product =
  cosine similarity), with an equivalent numpy scan fallback — same
  vectors, same scores, same ranking when FAISS isn't installed
- Two embedding modes:
  - **Demo mode (default, no API keys):** local TF-IDF embeddings — a real
    sparse retrieval model fitted on the corpus (vocabulary + idf weights),
    not a keyword-matching stub
  - **Live mode:** OpenAI / Azure OpenAI embeddings when keys are set
    (configuration in `.env.example`)
- Retrieval evaluation, not just retrieval: 6 labeled queries with known
  relevant documents, scored with precision@3 in the demo
- A FastAPI service (`GET /health`, `POST /search`) — the demo smoke-tests
  it in-process with TestClient

## Tech stack

Python · FAISS · FastAPI · numpy · TF-IDF embeddings (demo) /
OpenAI embeddings (live)

## Architecture

```mermaid
flowchart LR
    CORP[corpus/*.txt] --> EMB[embed<br/>TF-IDF demo / OpenAI live]
    EMB --> IDX[(FAISS IndexFlatIP<br/>or numpy scan)]
    Q[query] --> EMB
    EMB --> RANK[cosine ranking]
    IDX --> RANK
    RANK --> API[FastAPI /search<br/>ranked docs + scores]
    RANK --> EVAL[precision@k<br/>labeled queries]
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # only needed for live mode
```

## Run the demo

```bash
python demo.py                       # labeled queries + precision@3 + API check
uvicorn app:app --port 8000          # API: GET /health, POST /search
```

Sample output (excerpt):

```
Q: how delta lake time travel works  (relevant: delta_time_travel)
   0.4571  delta_time_travel: Delta Lake Time Travel  <-- relevant
   ...
   precision@3 = 0.33

Mean precision@3: 0.333 over 6 labeled queries
```

(With one relevant document per query, precision@3 tops out at 0.333 when
the relevant document ranks first — the demo reports the rank of every hit
so the quality signal is unambiguous.)

## Project structure

```
search.py   TF-IDF embedder, corpus loading, FAISS/numpy index, search,
            labeled queries + precision@k
app.py      FastAPI service (/health, /search)
demo.py     CLI demo: labeled queries, precision@k, API smoke test
corpus/     10 short data-engineering documents (the searchable corpus)
.env.example environment-variable template for live mode
```

## Skills demonstrated

Vector search system design · embeddings (sparse TF-IDF and dense hosted) ·
FAISS indexing · cosine-similarity ranking · retrieval evaluation
(precision@k, labeled relevance) · FastAPI service design

*Author: Naresh Guda*
