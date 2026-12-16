from eval import EVAL_SET, IDENT_SET, evaluate, make_hybrid
from eval_module import build_eval_set
from final_test import FRESH_PLAIN, FRESH_IDENT
from rerank import rerank_search


def reranked(q, k):
    return rerank_search(q, top_k=k)


SETS = [
    ("PLAIN-WORDS (14)", EVAL_SET),
    ("EXACT-NAME (8)", IDENT_SET),
    ("FRESH PLAIN (8)", FRESH_PLAIN),
    ("FRESH EXACT (6)", FRESH_IDENT),
    ("MODULE-LEVEL (9)", build_eval_set()),
]

if __name__ == "__main__":
    for name, qs in SETS:
        print("\n=====", name, "=====")
        evaluate("Hybrid 3:1", make_hybrid(3, 1), qs)
        evaluate("Hybrid 3:1 + re-ranker", reranked, qs)
        evaluate("Hybrid 3:1, looking at the top 20", make_hybrid(3, 1), qs, k=20)