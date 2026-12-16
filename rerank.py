from hybrid import hybrid_search

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank_search(question, top_k=5, pool=20, vector_weight=3, keyword_weight=1):
    # step 1: hybrid search finds 20 candidates
    candidates = hybrid_search(
        question, top_k=pool, pool=pool,
        vector_weight=vector_weight, keyword_weight=keyword_weight,
    )

    # step 2: the cross-encoder reads (question, chunk) pairs and scores each one
    pairs = [(question, f"{c['name']}\n{c['text']}") for c in candidates]
    scores = get_reranker().predict(pairs)

    # step 3: sort by the new scores and keep the best few
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    return [dict(c, score=round(float(s), 3)) for c, s in ranked[:top_k]]