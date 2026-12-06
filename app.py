"""FastAPI service for the semantic search engine.

GET  /health          -> {"status": "ok", "documents": N, "backend": ...}
POST /search {query, k} -> ranked results with cosine scores
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from search import SemanticSearch

app = FastAPI(title="Semantic Search Engine")
engine = SemanticSearch()


class SearchRequest(BaseModel):
    query: str
    k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(engine.docs),
            "backend": engine.backend}


@app.post("/search")
def search(req: SearchRequest):
    return {"query": req.query, "results": engine.search(req.query, req.k)}
