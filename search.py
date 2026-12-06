"""Semantic search over a small document corpus.

Pipeline: load corpus -> embed -> index -> rank by cosine similarity.

Embedding modes:
- Live mode: OpenAI / Azure OpenAI embeddings when API keys are set
  (coded; the demo does not require it).
- Demo mode (default, no keys): TF-IDF weighted bag-of-words vectors built
  locally — a real sparse-embedding retrieval model, not a keyword stub:
  ranking is by cosine similarity over the full weighted vector space.

Index: FAISS `IndexFlatIP` over L2-normalised vectors (= cosine) when
faiss is installed; otherwise an equivalent pure-numpy scan. Same vectors,
same scores, same ranking either way.
"""
from __future__ import annotations

import glob
import math
import os
import re
from collections import Counter, defaultdict

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "it", "its", "by", "with", "as", "at", "from",
    "how", "what", "which", "does", "do", "can",
}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class TfidfEmbedder:
    """TF-IDF embedder: fits a vocabulary + idf weights on the corpus."""

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, docs: list[str]) -> "TfidfEmbedder":
        df = Counter()
        for d in docs:
            df.update(set(tokens(d)))
        terms = sorted(df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = len(docs)
        self.idf = [math.log((n + 1) / (df[t] + 1)) + 1.0 for t in terms]
        return self

    def embed(self, text: str) -> list[float]:
        counts = Counter(tokens(text))
        vec = [0.0] * len(self.vocab)
        for term, c in counts.items():
            if term in self.vocab:
                i = self.vocab[term]
                vec[i] = (1 + math.log(c)) * self.idf[i]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OpenAIEmbedder:
    """Hosted embeddings (live mode). Same interface as TfidfEmbedder."""

    def __init__(self):
        from openai import AzureOpenAI, OpenAI  # imported lazily

        if os.getenv("AZURE_OPENAI_API_KEY"):
            self.client = AzureOpenAI(
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"))
            self.model = os.environ["AZURE_OPENAI_DEPLOYMENT"]
        else:
            self.client = OpenAI()
            self.model = os.getenv("OPENAI_EMBEDDING_MODEL",
                                   "text-embedding-3-small")

    def fit(self, docs: list[str]) -> "OpenAIEmbedder":
        return self

    def embed(self, text: str) -> list[float]:
        resp = self.client.embeddings.create(model=self.model, input=text)
        vec = resp.data[0].embedding
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def load_corpus(corpus_dir: str = "corpus") -> list[dict]:
    docs = []
    for path in sorted(glob.glob(os.path.join(corpus_dir, "*.txt"))):
        with open(path) as f:
            text = f.read().strip()
        title = text.splitlines()[0].strip()
        docs.append({"id": os.path.splitext(os.path.basename(path))[0],
                     "title": title, "text": text})
    return docs


class SemanticSearch:
    def __init__(self, corpus_dir: str = "corpus"):
        self.docs = load_corpus(corpus_dir)
        self.mode = "tfidf"
        self.embedder = TfidfEmbedder().fit([d["text"] for d in self.docs])
        if os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY"):
            try:
                self.embedder = OpenAIEmbedder().fit(
                    [d["text"] for d in self.docs])
                self.mode = "openai"
            except Exception:
                pass  # fall back to TF-IDF rather than failing the search
        self.vectors = [self.embedder.embed(d["text"]) for d in self.docs]
        self.index = self._build_index()

    def _build_index(self):
        try:
            import faiss
            import numpy as np
            arr = np.array(self.vectors, dtype="float32")
            index = faiss.IndexFlatIP(arr.shape[1])
            index.add(arr)
            return ("faiss", index)
        except ImportError:
            return ("numpy-scan", None)

    @property
    def backend(self) -> str:
        return self.index[0]

    def search(self, query: str, k: int = 3) -> list[dict]:
        import numpy as np
        q = np.array(self.embedder.embed(query), dtype="float32")
        kind, index = self.index
        if kind == "faiss":
            scores, idx = index.search(q.reshape(1, -1), k)
            pairs = [(float(scores[0][j]), int(idx[0][j]))
                     for j in range(len(idx[0])) if idx[0][j] >= 0]
        else:
            arr = np.array(self.vectors, dtype="float32")
            sims = arr @ q
            order = np.argsort(-sims)[:k]
            pairs = [(float(sims[i]), int(i)) for i in order]
        return [{"id": self.docs[i]["id"], "title": self.docs[i]["title"],
                 "score": round(score, 4)}
                for score, i in pairs if score > 0]


# Labeled queries for the precision@k evaluation in demo.py
LABELED_QUERIES = [
    {"query": "how delta lake time travel works",
     "relevant": ["delta_time_travel"]},
    {"query": "optimizing spark jobs and reducing shuffle",
     "relevant": ["spark_tuning"]},
    {"query": "streaming with watermarks and late data",
     "relevant": ["structured_streaming"]},
    {"query": "governing data access with unity catalog",
     "relevant": ["unity_catalog"]},
    {"query": "building a retrieval augmented generation system",
     "relevant": ["rag_basics"]},
    {"query": "data quality checks and expectations",
     "relevant": ["data_quality"]},
]


def precision_at_k(results: list[dict], relevant: list[str], k: int) -> float:
    hits = sum(1 for r in results[:k] if r["id"] in relevant)
    return hits / k
