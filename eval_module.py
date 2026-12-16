from chunker import chunk_all
from eval import evaluate, vector_only, keyword_only, make_hybrid

MODULE_QS = [
    {"question": "how many connections does the connection pool keep by default",
     "file": "adapters.py", "contains": "DEFAULT_POOLSIZE"},
    {"question": "how many times is a failed connection retried by default",
     "file": "adapters.py", "contains": "DEFAULT_RETRIES"},
    {"question": "what is the maximum number of redirects followed by default",
     "file": "models.py", "contains": "DEFAULT_REDIRECT_LIMIT"},
    {"question": "which status codes are treated as redirects",
     "file": "models.py", "contains": "REDIRECT_STATI"},
    {"question": "how many bytes are read at a time when downloading a response body",
     "file": "models.py", "contains": "CONTENT_CHUNK_SIZE"},
    {"question": "which file names are searched for saved login credentials",
     "file": "utils.py", "contains": "NETRC_FILES"},
    {"question": "what port numbers are assumed for http and https",
     "file": "utils.py", "contains": "DEFAULT_PORTS"},
    {"question": "which license is the library released under",
     "file": "__version__.py", "contains": "__license__"},
    {"question": "which names map to the 404 status code",
     "file": "status_codes.py", "contains": "not_found"},
]


def build_eval_set():
    chunks = [c for c in chunk_all("requests/src") if "(module-level" in c["name"]]
    eval_set = []
    for item in MODULE_QS:
        expected = [
            c["name"]
            for c in chunks
            if c["path"].replace("\\", "/").endswith(item["file"])
            and item["contains"] in c["text"]
        ]
        if not expected:
            print("WARNING: no module-level chunk in", item["file"], "contains", item["contains"])
            continue
        eval_set.append({"question": item["question"], "expected": expected})
    return eval_set


if __name__ == "__main__":
    qs = build_eval_set()
    print("Usable questions:", len(qs))
    if qs:
        print("\n===== MODULE-LEVEL QUESTIONS =====")
        evaluate("Vector only", vector_only, qs)
        evaluate("Keyword only", keyword_only, qs)
        evaluate("Hybrid 1:1", make_hybrid(1, 1), qs)
        evaluate("Hybrid 3:1", make_hybrid(3, 1), qs)