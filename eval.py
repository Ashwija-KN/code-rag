from collections import Counter

from chunker import chunk_all
from retriever import retrieve
from hybrid import hybrid_search, keyword_search, smart_hybrid_search

# Questions in plain words (no function names)
EVAL_SET = [
    {"question": "how do I shut down a session and free its connections",
     "expected": ["Session.close"]},
    {"question": "register a custom handler for web addresses that start with a given prefix",
     "expected": ["Session.mount"]},
    {"question": "find which connection handler should be used for a given web address",
     "expected": ["Session.get_adapter"]},
    {"question": "work out the character set from the Content-Type header",
     "expected": ["get_encoding_from_headers"]},
    {"question": "turn a Link header string into a list of dictionaries",
     "expected": ["parse_header_links"]},
    {"question": "fix a web address that contains unsafe or unescaped characters",
     "expected": ["requote_uri"]},
    {"question": "look up saved login credentials from the user's netrc file",
     "expected": ["get_netrc_auth"]},
    {"question": "pick which proxy to use for a particular web address",
     "expected": ["select_proxy"]},
    {"question": "what text identifies the library in the User-Agent header by default",
     "expected": ["default_user_agent"]},
    {"question": "figure out how many bytes are in a body object like a file or a string",
     "expected": ["super_len"]},
    {"question": "throw an error if the server answered with a 4xx or 5xx status",
     "expected": ["Response.raise_for_status"]},
    {"question": "validate and assemble the final web address including query parameters",
     "expected": ["PreparedRequest.prepare_url"]},
    {"question": "build the request body for uploading a document in a form",
     "expected": ["RequestEncodingMixin._encode_files"]},
    {"question": "check the TLS certificate settings before connecting",
     "expected": ["HTTPAdapter.cert_verify"]},
]

# Questions that are just an exact function name
IDENT_SET = [
    {"question": "get_netrc_auth", "expected": ["get_netrc_auth"]},
    {"question": "raise_for_status", "expected": ["Response.raise_for_status"]},
    {"question": "requote_uri", "expected": ["requote_uri"]},
    {"question": "select_proxy", "expected": ["select_proxy"]},
    {"question": "super_len", "expected": ["super_len"]},
    {"question": "parse_header_links", "expected": ["parse_header_links"]},
    {"question": "cert_verify", "expected": ["HTTPAdapter.cert_verify"]},
    {"question": "get_adapter", "expected": ["Session.get_adapter"]},
]


def vector_only(q, k):
    return retrieve(q, top_k=k)


def keyword_only(q, k):
    return keyword_search(q, top_k=k)


def make_hybrid(vw, kw):
    def fn(q, k):
        return hybrid_search(q, top_k=k, vector_weight=vw, keyword_weight=kw)
    return fn


def smart_hybrid(q, k):
    return smart_hybrid_search(q, top_k=k)


def evaluate(label, search_fn, eval_set, k=5):
    hits = 0
    rr_total = 0.0
    missed = []

    for item in eval_set:
        results = search_fn(item["question"], k)
        names = [r["name"] for r in results]

        rank = None
        for position, name in enumerate(names, start=1):
            if name in item["expected"]:
                rank = position
                break

        if rank:
            hits += 1
            rr_total += 1 / rank
        else:
            missed.append(item["question"])

    total = len(eval_set)
    print(f"\n{label}")
    print(f"  Hit@{k}: {hits}/{total} = {hits / total:.2f}")
    print(f"  MRR:    {rr_total / total:.3f}")
    for q in missed:
        print("  missed:", q)


def check_eval_sets():
    counts = Counter(c["name"] for c in chunk_all("requests/src"))
    for qs in (EVAL_SET, IDENT_SET):
        for item in qs:
            for name in item["expected"]:
                n = counts.get(name, 0)
                if n == 0:
                    print("WARNING: name not found:", name)
                elif n > 1:
                    print(f"WARNING: name appears {n} times (ambiguous):", name)


if __name__ == "__main__":
    check_eval_sets()
    for set_name, qs in (("PLAIN-WORDS QUESTIONS", EVAL_SET),
                         ("EXACT-NAME QUESTIONS", IDENT_SET)):
        print("\n=====", set_name, "=====")
        evaluate("Vector only", vector_only, qs)
        evaluate("Keyword only", keyword_only, qs)
        evaluate("Hybrid 1:1", make_hybrid(1, 1), qs)
        evaluate("Hybrid 3:1", make_hybrid(3, 1), qs)
        evaluate("Smart hybrid", smart_hybrid, qs)