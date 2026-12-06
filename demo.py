"""CLI demo: run the labeled queries, print ranked results and precision@k.

Runs with no API key (local TF-IDF embeddings). Also smoke-tests the
FastAPI app in-process when fastapi is installed.
"""
from search import LABELED_QUERIES, SemanticSearch, precision_at_k

K = 3


def main() -> None:
    engine = SemanticSearch()
    label = "local TF-IDF embeddings" if engine.mode == "tfidf" \
        else "OpenAI embeddings (live)"
    print(f"Semantic Search Engine  [mode: {label}, "
          f"index backend: {engine.backend}]")
    print(f"Indexed {len(engine.docs)} documents.\n")

    precisions = []
    for item in LABELED_QUERIES:
        results = engine.search(item["query"], K)
        p = precision_at_k(results, item["relevant"], K)
        precisions.append(p)
        print(f"Q: {item['query']}  (relevant: {', '.join(item['relevant'])})")
        for r in results:
            mark = " <-- relevant" if r["id"] in item["relevant"] else ""
            print(f"   {r['score']:.4f}  {r['id']}: {r['title']}{mark}")
        print(f"   precision@{K} = {p:.2f}\n")

    print(f"Mean precision@{K}: {sum(precisions) / len(precisions):.3f} "
          f"over {len(precisions)} labeled queries")

    try:
        from fastapi.testclient import TestClient
        from app import app
        client = TestClient(app)
        h = client.get("/health").json()
        s = client.post("/search", json={"query": "delta lake time travel",
                                         "k": 2}).json()
        print(f"\nFastAPI check: /health -> {h}")
        print(f"FastAPI check: /search top hit -> {s['results'][0]['id']} "
              f"({s['results'][0]['score']})")
    except ImportError:
        print("\n(fastapi not installed — API check skipped; "
              "pip install -r requirements.txt to enable)")


if __name__ == "__main__":
    main()
