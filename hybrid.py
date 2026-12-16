import os

from rank_bm25 import BM25Okapi

from chunker import chunk_all
from retriever import retrieve
from textutils import tokenize

REPO_FOLDER = "requests/src"

_chunks = None
_bm25 = None


def get_keyword_index():
    global _chunks, _bm25
    if _chunks is None:
        if not os.path.isdir(REPO_FOLDER):
            raise FileNotFoundError(
                f"{REPO_FOLDER} not found. Run: git clone --depth 1 https://github.com/psf/requests.git"
            )
        _chunks = chunk_all(REPO_FOLDER)
        corpus = [tokenize(f"{c['name']} {c['path']} {c['text']}") for c in _chunks]
        _bm25 = BM25Okapi(corpus)
    return _chunks, _bm25


def keyword_search(question, top_k=20):
    chunks, bm25 = get_keyword_index()
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:top_k]]


def key(c):
    return (c["path"].replace("\\", "/"), c["start_line"])


def hybrid_search(question, top_k=5, pool=20, vector_weight=1.0, keyword_weight=1.0):
    vector_results = retrieve(question, top_k=pool)
    keyword_results = keyword_search(question, top_k=pool)

    points = {}
    lookup = {}
    for results, weight in ((vector_results, vector_weight), (keyword_results, keyword_weight)):
        for rank, c in enumerate(results):
            k = key(c)
            lookup.setdefault(k, c)
            points[k] = points.get(k, 0) + weight / (60 + rank + 1)

    best = sorted(points, key=points.get, reverse=True)[:top_k]
    return [dict(lookup[k], score=round(points[k], 4)) for k in best]


def looks_like_identifier(question):
    q = question.strip()
    return len(q) > 0 and " " not in q


def smart_hybrid_search(question, top_k=5, pool=20):
    if looks_like_identifier(question):
        return hybrid_search(question, top_k=top_k, pool=pool,
                             vector_weight=1, keyword_weight=3)
    return hybrid_search(question, top_k=top_k, pool=pool,
                         vector_weight=3, keyword_weight=1)


if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type 'quit'): ")
        if question.strip().lower() == "quit":
            break

        for r in hybrid_search(question):
            path = r["path"].replace("\\", "/")
            print(f"\n{r['name']}  [{path}:{r['start_line']}-{r['end_line']}]  score={r['score']}")
            print(r["text"][:150].replace("\n", " "))